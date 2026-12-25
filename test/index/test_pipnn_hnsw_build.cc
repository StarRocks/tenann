// Copyright 2021-present StarRocks, Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The PiPNN graph build on its own: a whole HNSW graph from rows, searched through faiss.

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <random>
#include <set>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexHNSW.h"
#include "faiss/impl/HNSW.h"
#include "gtest/gtest.h"
#include "tenann/index/internal/pipnn/hnsw_pipnn_build.h"
#include "tenann/index/internal/pipnn/int8_rows.h"
#include "tenann/index/internal/pipnn/partition.h"
#include "test/alloc_failure_injector.h"

namespace tenann {
namespace pipnn {
namespace {

// Clusters whose rows vary along 8 directions: rows have near neighbors a graph can find, as real
// embeddings do, unlike Gaussian noise in every dimension.
std::vector<float> ClusteredRows(size_t n, size_t d, int seed, size_t clusters = 40,
                                 float spread = 0.3f) {
  constexpr size_t kLatent = 8;
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> centers(clusters * d), directions(kLatent * d);
  for (auto& c : centers) c = g(rng);
  for (auto& a : directions) a = g(rng);
  std::vector<float> x(n * d);
  for (size_t i = 0; i < n; i++) {
    const float* c = centers.data() + (i % clusters) * d;
    float z[kLatent];
    for (auto& v : z) v = g(rng);
    for (size_t j = 0; j < d; j++) {
      float v = c[j];
      for (size_t l = 0; l < kLatent; l++) v += spread * z[l] * directions[l * d + j];
      x[i * d + j] = v;
    }
  }
  return x;
}

// Unit rows of a reduction of inner product search to cosine: (y, sqrt(1 - |y|^2)), where the
// lengths |y| are those of items of very uneven weight, 0.014 at the median and 1 at most. The
// median row has 99.98% of its squared length in the last coordinate.
std::vector<float> DominantCoordinateRows(size_t n, size_t d, int seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> x(n * d);
  for (size_t i = 0; i < n; i++) {
    const float length = std::min(1.0f, 0.014f * std::exp(0.9f * g(rng)));
    float norm = 0;
    for (size_t j = 0; j + 1 < d; j++) {
      x[i * d + j] = g(rng);
      norm += x[i * d + j] * x[i * d + j];
    }
    norm = std::sqrt(norm);
    for (size_t j = 0; j + 1 < d; j++) x[i * d + j] *= length / norm;
    x[i * d + d - 1] = std::sqrt(1 - length * length);
  }
  return x;
}

const HnswPipnnResult kBuilt = HnswPipnnResult::kBuilt;

faiss::HNSW EmptyGraph(int M, int ef_construction) {
  faiss::HNSW hnsw(M);
  hnsw.efConstruction = ef_construction;
  return hnsw;
}

// Every link is a row of that level, not the row itself, listed once, with no gap before it.
void ExpectValidGraph(const faiss::HNSW& hnsw, size_t n) {
  ASSERT_EQ(hnsw.levels.size(), n);
  ASSERT_GE(hnsw.entry_point, 0);
  ASSERT_EQ(hnsw.levels[hnsw.entry_point] - 1, hnsw.max_level);
  for (int level = 0; level <= hnsw.max_level; level++) {
    for (size_t i = 0; i < n; i++) {
      if (hnsw.levels[i] <= level) continue;
      size_t begin, end;
      hnsw.neighbor_range(i, level, &begin, &end);
      std::set<int32_t> seen;
      bool ended = false;
      for (size_t j = begin; j < end; j++) {
        const int32_t v = hnsw.neighbors[j];
        if (v < 0) {
          ended = true;
          continue;
        }
        ASSERT_FALSE(ended) << "a link after a gap, row " << i << " level " << level;
        ASSERT_LT(size_t(v), n);
        ASSERT_NE(size_t(v), i);
        ASSERT_GT(hnsw.levels[v], level) << "a link to a row that is not on level " << level;
        ASSERT_TRUE(seen.insert(v).second)
            << "row " << i << " links " << v << " twice on level " << level;
      }
    }
  }
}

size_t CountUnreached(const faiss::HNSW& hnsw, size_t n) {
  std::vector<char> seen(n, 0);
  std::vector<int32_t> todo{hnsw.entry_point};
  seen[hnsw.entry_point] = 1;
  size_t reached = 1;
  while (!todo.empty()) {
    const int32_t u = todo.back();
    todo.pop_back();
    size_t begin, end;
    hnsw.neighbor_range(u, 0, &begin, &end);
    for (size_t j = begin; j < end && hnsw.neighbors[j] >= 0; j++) {
      if (!seen[hnsw.neighbors[j]]) {
        seen[hnsw.neighbors[j]] = 1;
        reached++;
        todo.push_back(hnsw.neighbors[j]);
      }
    }
  }
  return n - reached;
}

// Recall@10 of the graph over the float rows, searched by faiss, against the exact results.
double Recall(const std::vector<float>& x, size_t d, faiss::HNSW graph, int M,
              const std::vector<float>& queries, int ef_search = 64) {
  const size_t n = x.size() / d, nq = queries.size() / d;
  faiss::IndexHNSWFlat index(int(d), M);
  index.storage->add(n, x.data());
  index.ntotal = n;
  index.hnsw = std::move(graph);
  index.hnsw.efSearch = ef_search;
  std::vector<float> dist(nq * 10), exact_dist(nq * 10);
  std::vector<faiss::idx_t> ids(nq * 10), exact(nq * 10);
  index.search(nq, queries.data(), 10, dist.data(), ids.data());
  faiss::IndexFlatL2 flat(d);
  flat.add(n, x.data());
  flat.search(nq, queries.data(), 10, exact_dist.data(), exact.data());
  size_t hit = 0;
  for (size_t q = 0; q < nq; q++) {
    for (int j = 0; j < 10; j++)
      hit += std::count(exact.begin() + q * 10, exact.begin() + q * 10 + 10, ids[q * 10 + j]);
  }
  return double(hit) / (nq * 10);
}

class PipnnHnswBuildTest : public ::testing::TestWithParam<const char*> {
 protected:
  void SetUp() override {
    k_ = KernelsFor(GetParam());
    if (k_ == nullptr) {
      GTEST_SKIP() << "NOT TESTED: this CPU has no " << GetParam() << ", so the graph build with "
                   << "these kernels did not run";
    }
  }
  const Int8Kernels* k_ = nullptr;
};

TEST_P(PipnnHnswBuildTest, BuildsAGraphThatSearchesAsWellAsInsertion) {
  const size_t n = 20000, d = 48;
  const int M = 16;
  std::vector<float> x = ClusteredRows(n + 200, d, 1);
  const std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);

  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 48, false, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  EXPECT_EQ(CountUnreached(graph, n), 0u);
  // 48 blocks per row asked for. First-level groups that already fit a block are not split 3 ways,
  // and merged small groups drop a row's repeats, so it is under.
  EXPECT_GT(stats.level0.blocks, n * 24 / kMaxBlockRows);
  EXPECT_GT(double(stats.level0.block_rows) / n, 24.0);
  EXPECT_LE(double(stats.level0.block_rows) / n, 48.0);
  EXPECT_EQ(stats.level0.copies, 0u);

  // The levels are the ones insertion draws for the same number of rows.
  faiss::IndexHNSWFlat inserted(int(d), M);
  inserted.hnsw.efConstruction = 40;
  inserted.add(n, x.data());
  EXPECT_EQ(graph.levels, inserted.hnsw.levels);
  EXPECT_EQ(graph.max_level, inserted.hnsw.max_level);

  const double recall = Recall(x, d, graph, M, queries);
  const double inserted_recall = Recall(x, d, inserted.hnsw, M, queries);
  EXPECT_GT(recall, 0.95) << "insertion " << inserted_recall;
  EXPECT_GT(recall, inserted_recall - 0.02) << "insertion " << inserted_recall;

  // A row's nearest row is among its links nearly always.
  faiss::IndexFlatL2 flat(d);
  flat.add(n, x.data());
  const size_t sample = 500;
  std::vector<float> nn_dist(sample * 2);
  std::vector<faiss::idx_t> nn(sample * 2);
  flat.search(sample, x.data(), 2, nn_dist.data(), nn.data());
  size_t linked = 0;
  for (size_t i = 0; i < sample; i++) {
    size_t begin, end;
    graph.neighbor_range(i, 0, &begin, &end);
    linked += std::count(&graph.neighbors[begin], &graph.neighbors[begin] + (end - begin),
                         int32_t(nn[i * 2 + 1])) > 0;
  }
  EXPECT_GT(linked, sample * 9 / 10);
}

TEST_P(PipnnHnswBuildTest, BuildsTheSameGraphWhateverTheThreadCount) {
  // Rows with repeats and a pool smaller than the level-0 degree, over several levels.
  const size_t n = 12000, d = 33;
  const int M = 8;
  std::vector<float> x = ClusteredRows(n, d, 3);
  for (size_t i = 100; i < n; i += 97) std::copy_n(&x[(i - 50) * d], d, &x[i * d]);
  faiss::HNSW reference;
  for (int threads : {1, 8, 3}) {
    faiss::HNSW graph = EmptyGraph(M, 40);
    HnswPipnnStats stats;
    ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {12, 10, false, threads}, &graph, &stats),
              kBuilt);
    EXPECT_GT(stats.level0.copies, 100u);
    if (threads == 1) {
      ExpectValidGraph(graph, n);
      if (HasFatalFailure()) return;
      ASSERT_GE(graph.max_level, 2);
      reference = std::move(graph);
      continue;
    }
    EXPECT_EQ(graph.levels, reference.levels) << threads << " threads";
    EXPECT_EQ(graph.entry_point, reference.entry_point) << threads << " threads";
    EXPECT_EQ(graph.max_level, reference.max_level) << threads << " threads";
    ASSERT_EQ(graph.neighbors.size(), reference.neighbors.size());
    EXPECT_TRUE(
        std::equal(graph.neighbors.begin(), graph.neighbors.end(), reference.neighbors.begin()))
        << threads << " threads";
  }
}

INSTANTIATE_TEST_SUITE_P(Levels, PipnnHnswBuildTest, ::testing::Values("avx512vnni", "avx2"));

class PipnnHnswBuildBestKernelsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    k_ = BestKernels();
    if (k_ == nullptr) GTEST_SKIP() << "this CPU has no PiPNN kernels";
  }
  const Int8Kernels* k_ = nullptr;
};

// The blocks of a partition: every row is in some block, in at most the blocks asked for, and no
// block is over the limit. The same blocks come out for any thread count.
TEST_F(PipnnHnswBuildBestKernelsTest, PartitionCoversEveryRowWithBoundedBlocks) {
  const size_t n = 30000, d = 24;
  const std::vector<float> x = ClusteredRows(n, d, 4);
  Rows8 rows;
  ASSERT_TRUE(EncodeRows(*k_, x.data(), n, d, false, 4, &rows));
  std::vector<std::vector<int32_t>> reference;
  for (int threads : {1, 8}) {
    std::vector<std::vector<std::vector<int32_t>>> per_thread(threads);
    PartitionStats stats;
    PartitionIntoBlocks(
        rows, *k_, {}, 16, 77, threads,
        [&](const int32_t* ids, size_t s, int thread) {
          per_thread[thread].emplace_back(ids, ids + s);
        },
        &stats);
    std::vector<std::vector<int32_t>> blocks;
    for (auto& t : per_thread) blocks.insert(blocks.end(), t.begin(), t.end());
    std::sort(blocks.begin(), blocks.end());
    ASSERT_EQ(stats.blocks, blocks.size());
    std::vector<int> count(n, 0);
    size_t total = 0;
    for (const auto& b : blocks) {
      ASSERT_LE(b.size(), kMaxBlockRows);
      ASSERT_TRUE(std::is_sorted(b.begin(), b.end()));
      ASSERT_TRUE(std::adjacent_find(b.begin(), b.end()) == b.end()) << "a row twice in a block";
      for (int32_t id : b) count[id]++;
      total += b.size();
    }
    ASSERT_EQ(stats.block_rows, total);
    for (size_t i = 0; i < n; i++) {
      ASSERT_GE(count[i], 1) << "row " << i << " is in no block";
      ASSERT_LE(count[i], 16 * kSecondFanout) << "row " << i;
    }
    EXPECT_GT(double(total) / n, 24.0);
    if (threads == 1) {
      reference = std::move(blocks);
    } else {
      EXPECT_EQ(blocks, reference);
    }
  }

  // A fan-out beyond a quarter of the centers is held at that, however much is asked for: the
  // first 4000 rows get 1000 centers, and a row joins 250 of them at most.
  std::vector<int32_t> some(4000);
  for (size_t i = 0; i < some.size(); i++) some[i] = int32_t(i);
  std::vector<int> count(some.size(), 0);
  PartitionStats stats;
  PartitionIntoBlocks(
      rows, *k_, some, 100000, 77, 1,
      [&](const int32_t* ids, size_t s, int) {
        for (size_t i = 0; i < s; i++) count[ids[i]]++;
      },
      &stats);
  for (size_t i = 0; i < some.size(); i++) {
    ASSERT_GE(count[i], 1) << "row " << i;
    ASSERT_LE(count[i], 250 * kSecondFanout) << "row " << i;
  }
}

// Three islands of 30 rows, each far tighter than its distance to anything else: every candidate
// of an island row is in its island, no row outside links into it, and a walk from the entry point
// misses all 90. The repair links them the way insertion links a row, and a walk reaches them all.
TEST_F(PipnnHnswBuildBestKernelsTest, RepairReachesRowsThePoolsLeftOut) {
  const size_t n = 8000, d = 24, island = 30;
  const int M = 8;
  std::vector<float> x = ClusteredRows(n, d, 5);
  std::mt19937 rng(55);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<size_t> island_rows;
  for (size_t k = 0; k < 3; k++) {
    std::vector<float> center(d);
    for (auto& c : center) c = 3 * g(rng);
    for (size_t i = 0; i < island; i++) {
      const size_t row = 1000 + k * 2500 + i * 7;
      island_rows.push_back(row);
      for (size_t j = 0; j < d; j++) x[row * d + j] = center[j] + 1e-3f * g(rng);
    }
  }
  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, false, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  EXPECT_GE(stats.unreached_rows, 3 * island - 2);  // an entry point inside an island reaches it
  EXPECT_LE(stats.unreached_rows, n / kMaxUnreachedShare);
  EXPECT_GE(stats.repaired_rows, stats.unreached_rows);
  EXPECT_EQ(CountUnreached(graph, n), 0u);
  EXPECT_EQ(stats.unreached_after_repair, 0u);

  // A search is not a walk: it follows the nearest rows only, and an island hangs on the few links
  // the repair's insertions left in rows around it. Two of the three islands are found here.
  faiss::IndexHNSWFlat index(int(d), M);
  index.storage->add(n, x.data());
  index.ntotal = n;
  index.hnsw = std::move(graph);
  index.hnsw.efSearch = 64;
  size_t in_island = 0;
  for (size_t row : island_rows) {
    float dist[10];
    faiss::idx_t ids[10];
    index.search(1, &x[row * d], 10, dist, ids);
    for (faiss::idx_t id : ids) {
      in_island += std::count(island_rows.begin(), island_rows.end(), size_t(id)) > 0 &&
                   (size_t(id) - 1000) / 2500 == (row - 1000) / 2500;
    }
  }
  EXPECT_GE(in_island, island * 10);
}

// The entry point, the first row of the top level, inside such an island: its walk covers the
// island and nothing else, which says nothing about the graph. The walk then starts from a row
// that reaches the bulk, and the island is what the repair links. With a second row on the top
// level that row becomes the entry point; with the top level to itself the entry point stays, and
// searches leave its island through the upper levels.
TEST_F(PipnnHnswBuildBestKernelsTest, AnEntryPointInAnIslandDoesNotCondemnTheGraph) {
  struct Case {
    int M;
    size_t n;
    size_t top_rows;
  };
  for (const Case& c : {Case{8, 8000, 2}, Case{10, 10000, 1}}) {
    SCOPED_TRACE("M " + std::to_string(c.M) + " n " + std::to_string(c.n));
    const size_t n = c.n, d = 24, island = 30;
    // The levels depend on the number of rows and M alone.
    faiss::HNSW probe(c.M);
    const int max_level = probe.prepare_level_tab(n);
    std::vector<size_t> top;
    for (size_t i = 0; i < n; i++) {
      if (probe.levels[i] - 1 == max_level) top.push_back(i);
    }
    ASSERT_EQ(top.size(), c.top_rows);
    const size_t entry = top[0];

    std::vector<float> all = ClusteredRows(n + 200, d, 5);
    const std::vector<float> queries(all.begin() + n * d, all.end());
    all.resize(n * d);
    std::mt19937 rng(55);
    std::normal_distribution<float> g(0.0f, 1.0f);
    std::vector<float> center(d);
    for (auto& v : center) v = 3 * g(rng);
    std::vector<size_t> island_rows;
    for (size_t i = 0; i < island; i++) {
      const size_t row = (entry + i * 7) % n;
      island_rows.push_back(row);
      for (size_t j = 0; j < d; j++) all[row * d + j] = center[j] + 1e-3f * g(rng);
    }

    faiss::HNSW graph = EmptyGraph(c.M, 40);
    HnswPipnnStats stats;
    ASSERT_EQ(BuildHnswGraph(*k_, all.data(), n, d, {48, 24, false, 8}, &graph, &stats), kBuilt);
    ExpectValidGraph(graph, n);
    if (HasFatalFailure()) return;
    // The island, give or take a row, not the 7,970 rows the entry point's own walk misses.
    EXPECT_GE(stats.unreached_rows, island - 2);
    EXPECT_LE(stats.unreached_rows, 2 * island);
    EXPECT_EQ(stats.unreached_after_repair, 0u);
    EXPECT_EQ(size_t(graph.entry_point), c.top_rows > 1 ? top[1] : entry);
    if (c.top_rows > 1) EXPECT_EQ(CountUnreached(graph, n), 0u);

    // Rows of the bulk are found as well as ever, the entry point's island or not.
    EXPECT_GT(Recall(all, d, graph, c.M, queries), 0.93);
    // And the island is found from outside it.
    faiss::IndexHNSWFlat index(int(d), c.M);
    index.storage->add(n, all.data());
    index.ntotal = n;
    index.hnsw = std::move(graph);
    index.hnsw.efSearch = 64;
    size_t in_island = 0;
    for (size_t row : island_rows) {
      float dist[10];
      faiss::idx_t ids[10];
      index.search(1, &all[row * d], 10, dist, ids);
      for (faiss::idx_t id : ids) {
        in_island += std::count(island_rows.begin(), island_rows.end(), size_t(id)) > 0;
      }
    }
    EXPECT_GT(in_island, island * 10 * 9 / 10);
  }
}

// Out of memory at any allocation of the build, on any thread: the build ends with std::bad_alloc
// (or goes on, where the allocation was one it can do without), not with a crash, a hang or a
// held lock, and the next build is as good as ever.
TEST_F(PipnnHnswBuildBestKernelsTest, RunsOutOfMemoryCleanlyAtAnyAllocation) {
  const size_t n = 6000, d = 24;
  const int M = 8;
  std::vector<float> x = ClusteredRows(n, d, 5);
  // Islands for the repair, and repeated rows.
  std::mt19937 rng(55);
  std::normal_distribution<float> g(0.0f, 1.0f);
  for (size_t k = 0; k < 3; k++) {
    std::vector<float> center(d);
    for (auto& v : center) v = 3 * g(rng);
    for (size_t i = 0; i < 30; i++) {
      const size_t row = 1000 + k * 1500 + i * 7;
      for (size_t j = 0; j < d; j++) x[row * d + j] = center[j] + 1e-3f * g(rng);
    }
  }
  for (size_t i = 100; i < n; i += 97) std::copy_n(&x[(i - 50) * d], d, &x[i * d]);
  const HnswPipnnParams params{48, 24, false, 4};

  faiss::HNSW reference = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  AllocFailureInjector::Arm(0);
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, params, &reference, &stats), kBuilt);
  const long allocations = AllocFailureInjector::Disarm();
  ASSERT_GT(allocations, 100);
  ASSERT_GT(stats.repaired_rows, 0u);

  // The first allocations one by one, then steps through the rest. A failure the build absorbs
  // (the scratch buffer of a sort, which the standard library asks for without insisting) must
  // leave the graph as it is without one.
  std::vector<long> fail_at;
  for (long k = 1; k <= 12; k++) fail_at.push_back(k);
  for (long k = 13; k <= allocations; k += std::max(1L, allocations / 24)) fail_at.push_back(k);
  size_t thrown = 0;
  for (long k : fail_at) {
    faiss::HNSW graph = EmptyGraph(M, 40);
    bool bad_alloc = false;
    HnswPipnnResult result = kBuilt;
    AllocFailureInjector::Arm(k);
    try {
      result = BuildHnswGraph(*k_, x.data(), n, d, params, &graph, &stats);
    } catch (const std::bad_alloc&) {
      bad_alloc = true;
    }
    AllocFailureInjector::Disarm();
    thrown += bad_alloc;
    if (bad_alloc) continue;
    ASSERT_EQ(result, kBuilt) << "allocation " << k;
    ASSERT_EQ(graph.neighbors.size(), reference.neighbors.size()) << "allocation " << k;
    ASSERT_TRUE(
        std::equal(graph.neighbors.begin(), graph.neighbors.end(), reference.neighbors.begin()))
        << "allocation " << k;
  }
  EXPECT_GT(thrown, fail_at.size() / 4);

  faiss::HNSW graph = EmptyGraph(M, 40);
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, params, &graph, &stats), kBuilt);
  EXPECT_EQ(graph.entry_point, reference.entry_point);
  ASSERT_EQ(graph.neighbors.size(), reference.neighbors.size());
  EXPECT_TRUE(
      std::equal(graph.neighbors.begin(), graph.neighbors.end(), reference.neighbors.begin()));
}

// All islands: 20 clusters of 400 rows, each far tighter than the gaps between them. The batch
// graph has no way from one cluster to the next, and nearly every row is out of reach of the entry
// point. Repairing them one at a time is insertion on one thread, so the graph is given up.
TEST_F(PipnnHnswBuildBestKernelsTest, GivesUpAGraphWithTooManyRowsOutOfReach) {
  const size_t n = 8000, d = 24;
  const std::vector<float> x = ClusteredRows(n, d, 5, 20, 1e-3f);
  faiss::HNSW graph = EmptyGraph(8, 40);
  HnswPipnnStats stats;
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, false, 8}, &graph, &stats),
            HnswPipnnResult::kTooManyUnreached);
  EXPECT_GT(stats.unreached_rows, n / 2);
  EXPECT_EQ(stats.repaired_rows, 0u);
  // The rows are far enough apart for the codes: this is not what the code check is for.
  EXPECT_GT(stats.level0.pair_steps, kMinPairSteps);
}

// Unit rows with nearly all of their length in one coordinate, as a reduction of inner product
// search to cosine makes them: with one code range for every dimension the other coordinates round
// to a step or two, and most rows share their codes. Found from the codes, before any block is
// built.
TEST_F(PipnnHnswBuildBestKernelsTest, GivesUpRowsItsCodesCannotTellApart) {
  const size_t n = 8000, d = 33;
  const std::vector<float> x = DominantCoordinateRows(n, d, 9);
  faiss::HNSW graph = EmptyGraph(8, 40);
  HnswPipnnStats stats;
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, true, 8}, &graph, &stats),
            HnswPipnnResult::kCoarseCodes);
  EXPECT_GT(stats.level0.pair_steps, 0.0);
  EXPECT_LT(stats.level0.pair_steps, kMinPairSteps);
  EXPECT_EQ(stats.level0.blocks, 0u);
  // The same directions without the dominant coordinate are rows like any others.
  std::vector<float> spread(n * (d - 1));
  for (size_t i = 0; i < n; i++) {
    float norm = 0;
    for (size_t j = 0; j + 1 < d; j++) norm += x[i * d + j] * x[i * d + j];
    norm = std::sqrt(norm);
    for (size_t j = 0; j + 1 < d; j++) spread[i * (d - 1) + j] = x[i * d + j] / norm;
  }
  graph = EmptyGraph(8, 40);
  EXPECT_EQ(BuildHnswGraph(*k_, spread.data(), n, d - 1, {48, 24, true, 8}, &graph, &stats),
            kBuilt);
  EXPECT_GT(stats.level0.pair_steps, 3.0 * kMinPairSteps);
}

// Rows repeated many times (zero vectors of a cosine column, say) are built once and found with
// their first copy.
TEST_F(PipnnHnswBuildBestKernelsTest, RepeatedRowsAreFoundWithTheirFirstCopy) {
  const size_t n = 9000, d = 16;
  const int M = 8;
  std::vector<float> x = ClusteredRows(n, d, 6);
  // Rows 3000..3299 are all zero, and every row from 6000 on repeats the row 6000 before it.
  std::fill(x.begin() + 3000 * d, x.begin() + 3300 * d, 0.f);
  for (size_t i = 6000; i < n; i++) std::copy_n(&x[(i - 6000) * d], d, &x[i * d]);
  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, false, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  // 299 more zero rows, and 3000 repeats.
  EXPECT_EQ(stats.level0.copies, 299u + 3000u);
  EXPECT_EQ(CountUnreached(graph, n), 0u);

  faiss::IndexHNSWFlat index(int(d), M);
  index.storage->add(n, x.data());
  index.ntotal = n;
  index.hnsw = std::move(graph);
  index.hnsw.efSearch = 64;
  size_t found = 0;
  const size_t probes = 200;
  for (size_t q = 0; q < probes; q++) {
    const size_t row = q * 13;  // below 3000: one repeat, at row + 6000
    float dist[10];
    faiss::idx_t ids[10];
    index.search(1, &x[row * d], 10, dist, ids);
    found += std::count(ids, ids + 10, faiss::idx_t(row)) &&
             std::count(ids, ids + 10, faiss::idx_t(row + 6000));
  }
  EXPECT_GT(found, probes * 95 / 100);
}

TEST_F(PipnnHnswBuildBestKernelsTest, LeavesRowsItCannotEncodeToTheCaller) {
  const size_t n = 6000, d = 20;
  HnswPipnnStats stats;
  for (float bad :
       {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    std::vector<float> x = ClusteredRows(n, d, 7);
    x[4321 * d + 7] = bad;
    faiss::HNSW graph = EmptyGraph(8, 40);
    EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {12, 24, false, 4}, &graph, &stats),
              HnswPipnnResult::kUnencodableRows);
  }
  // One row over and over: nothing to link.
  std::vector<float> same(n * d, 0.25f);
  faiss::HNSW graph = EmptyGraph(8, 40);
  EXPECT_EQ(BuildHnswGraph(*k_, same.data(), n, d, {12, 24, true, 4}, &graph, &stats),
            HnswPipnnResult::kUnencodableRows);
  // All but a few values the same: the quantile range has no width.
  std::vector<float> flat(n * d, 0.f);
  for (size_t i = 0; i < n; i += 100) flat[i * d + (i / 100) % d] = float(1 + i % 7);
  graph = EmptyGraph(8, 40);
  EXPECT_EQ(BuildHnswGraph(*k_, flat.data(), n, d, {12, 24, false, 4}, &graph, &stats),
            HnswPipnnResult::kUnencodableRows);
}

}  // namespace
}  // namespace pipnn
}  // namespace tenann
