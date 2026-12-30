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
#include <string>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexHNSW.h"
#include "faiss/impl/HNSW.h"
#include "faiss/utils/distances.h"
#include "gtest/gtest.h"
#include "tenann/index/internal/pipnn/hnsw_pipnn_build.h"
#include "tenann/index/internal/pipnn/insert_layer.h"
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

// Clustered rows scaled to lengths within |spread| of 1 either way, evenly drawn: a standard
// deviation of spread / sqrt(3).
std::vector<float> RowsOfLengthsAround1(size_t n, size_t d, int seed, float spread) {
  std::vector<float> x = ClusteredRows(n, d, seed);
  std::mt19937 rng(seed + 1);
  std::uniform_real_distribution<float> lengths(1 - spread, 1 + spread);
  for (size_t i = 0; i < n; i++) {
    float norm = 0;
    for (size_t j = 0; j < d; j++) norm += x[i * d + j] * x[i * d + j];
    const float scale = lengths(rng) / std::sqrt(norm);
    for (size_t j = 0; j < d; j++) x[i * d + j] *= scale;
  }
  return x;
}

// Unit rows of a reduction of inner product search to cosine, (y, sqrt(1 - |y|^2)), from items of
// very uneven weight: |y| is 0.02, but for one row in a hundred, where it is 1. All but 0.04% of
// the squared length of the others is the last coordinate. Coded around their center the rows
// lose that coordinate, but the one code range still has to reach the long rows, and leaves the
// others a step or two in every dimension.
std::vector<float> UnevenLengthRows(size_t n, size_t d, int seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> x(n * d);
  for (size_t i = 0; i < n; i++) {
    const float length = i % 100 == 0 ? 1.0f : 0.02f;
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

// Unit rows that share one dominant coordinate, as a reduction of inner product search to cosine
// makes them from items of like lengths: (y, sqrt(1 - |y|^2)) with clustered y of lengths 0.01 to
// 0.03. All but a few thousandths of every row is the last coordinate.
std::vector<float> SharedCoordinateRows(size_t n, size_t d, int seed) {
  std::vector<float> y = ClusteredRows(n, d - 1, seed);
  std::mt19937 rng(seed + 1);
  std::uniform_real_distribution<float> lengths(0.01f, 0.03f);
  std::vector<float> x(n * d);
  for (size_t i = 0; i < n; i++) {
    float norm = 0;
    for (size_t j = 0; j + 1 < d; j++) norm += y[i * (d - 1) + j] * y[i * (d - 1) + j];
    const float length = lengths(rng);
    for (size_t j = 0; j + 1 < d; j++) x[i * d + j] = y[i * (d - 1) + j] * length / std::sqrt(norm);
    x[i * d + d - 1] = std::sqrt(1 - length * length);
  }
  return x;
}

// Clustered rows of small integers from an integer generator: the same floats whatever the
// compiler and the standard library, for tests that pin a graph down.
std::vector<float> IntegerRows(size_t n, size_t d, uint64_t seed, size_t clusters = 40) {
  auto next = [&seed] {
    uint64_t z = (seed += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  };
  std::vector<int> centers(clusters * d);
  for (int& c : centers) c = int(next() % 49) - 24;
  std::vector<float> x(n * d);
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < d; j++) {
      x[i * d + j] = float(centers[(i % clusters) * d + j] + int(next() % 33) - 16);
    }
  }
  return x;
}

// FNV-1a over the levels, the entry point and every link.
uint64_t GraphHash(const faiss::HNSW& hnsw) {
  uint64_t h = 0xcbf29ce484222325ull;
  auto mix = [&h](const void* p, size_t bytes) {
    for (size_t i = 0; i < bytes; i++) {
      h = (h ^ static_cast<const uint8_t*>(p)[i]) * 0x100000001b3ull;
    }
  };
  mix(hnsw.levels.data(), hnsw.levels.size() * sizeof(hnsw.levels[0]));
  mix(&hnsw.entry_point, sizeof(hnsw.entry_point));
  mix(&hnsw.max_level, sizeof(hnsw.max_level));
  mix(hnsw.neighbors.data(), hnsw.neighbors.size() * sizeof(hnsw.neighbors[0]));
  return h;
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
  ASSERT_EQ(*std::max_element(hnsw.levels.begin(), hnsw.levels.end()) - 1, hnsw.max_level);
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

bool SameLinks(const LayerGraph& a, const LayerGraph& b) {
  return a.n == b.n && a.degree == b.degree && a.next_copy == b.next_copy &&
         std::equal(a.links.get(), a.links.get() + a.n * a.degree, b.links.get());
}

// Recall@10 of the graph over the float rows, searched by faiss, against the exact results.
double Recall(const std::vector<float>& x, size_t d, faiss::HNSW graph, int M,
              const std::vector<float>& queries, int ef_search = 64,
              faiss::MetricType metric = faiss::METRIC_L2) {
  const size_t n = x.size() / d, nq = queries.size() / d;
  faiss::IndexHNSWFlat index(int(d), M, metric);
  index.storage->add(n, x.data());
  index.ntotal = n;
  index.hnsw = std::move(graph);
  index.hnsw.efSearch = ef_search;
  std::vector<float> dist(nq * 10), exact_dist(nq * 10);
  std::vector<faiss::idx_t> ids(nq * 10), exact(nq * 10);
  index.search(nq, queries.data(), 10, dist.data(), ids.data());
  faiss::IndexFlat flat(d, metric);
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
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 48, 8}, &graph, &stats), kBuilt);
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

// Rows whose lengths spread 5.8%, compared by inner product: searches find what they find in the
// inserted graph, and the graph does not depend on the thread count.
TEST_P(PipnnHnswBuildTest, BuildsAnInnerProductGraphThatSearchesAsWellAsInsertion) {
  const size_t n = 20000, d = 48;
  const int M = 16;
  const auto kIp = faiss::METRIC_INNER_PRODUCT;
  std::vector<float> x = RowsOfLengthsAround1(n + 200, d, 1, 0.1f);
  const std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);
  faiss::IndexHNSWFlat inserted(int(d), M, kIp);
  inserted.hnsw.efConstruction = 40;
  inserted.add(n, x.data());
  const double inserted_recall = Recall(x, d, inserted.hnsw, M, queries, 64, kIp);

  faiss::HNSW reference;
  for (int threads : {1, 8}) {
    faiss::HNSW graph(inserted.hnsw);
    graph.reset();
    ASSERT_TRUE(graph.is_similarity);
    HnswPipnnStats stats;
    ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 48, threads, true}, &graph, &stats), kBuilt);
    EXPECT_TRUE(graph.is_similarity);
    EXPECT_NEAR(stats.level0.length_spread, 0.1 / std::sqrt(3), 0.003);
    EXPECT_EQ(CountUnreached(graph, n), 0u);
    if (threads == 1) {
      ExpectValidGraph(graph, n);
      if (HasFatalFailure()) return;
      const double recall = Recall(x, d, graph, M, queries, 64, kIp);
      EXPECT_GT(recall, 0.95) << "insertion " << inserted_recall;
      EXPECT_GT(recall, inserted_recall - 0.02) << "insertion " << inserted_recall;
      reference = std::move(graph);
    } else {
      EXPECT_TRUE(std::equal(graph.neighbors.begin(), graph.neighbors.end(),
                             reference.neighbors.begin(), reference.neighbors.end()));
    }
  }
}

// Rows that fit one block are compared all to all, so the first link of a row is the row nearest to
// it: the one with the largest product, or the least distance by L2. Lengths spread 8.7%, enough
// for the two to be different rows more often than not, and for a link to be worth less at one end
// than at the other.
TEST_P(PipnnHnswBuildTest, TheFirstLinkIsTheNearestRowByTheMetric) {
  const size_t n = 1000, d = 24;
  const std::vector<float> x = RowsOfLengthsAround1(n, d, 9, 0.15f);
  std::vector<faiss::idx_t> nearest[2];
  for (bool inner_product : {false, true}) {
    faiss::IndexFlat flat(d, inner_product ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
    flat.add(n, x.data());
    std::vector<float> dist(n * 2);
    std::vector<faiss::idx_t> ids(n * 2);
    flat.search(n, x.data(), 2, dist.data(), ids.data());
    for (size_t i = 0; i < n; i++) {
      nearest[inner_product].push_back(ids[i * 2] == faiss::idx_t(i) ? ids[i * 2 + 1] : ids[i * 2]);
    }
    LayerParams params;
    params.degree = 32;
    params.top_fanout = 16;
    params.candidates = 4;  // few, so that a candidate with a wrong key drives out the nearest
    params.inner_product = inner_product;
    params.seed = 5;
    params.threads = 4;
    LayerGraph graph;
    LayerStats stats;
    ASSERT_EQ(BuildLayer(*k_, x.data(), n, d, params, &graph, &stats), LayerResult::kBuilt);
    size_t first = 0;
    for (size_t i = 0; i < n; i++) first += graph.links[i * 32] == nearest[inner_product][i];
    // Codes round, which can swap two rows about as near.
    EXPECT_GE(first, n * 95 / 100) << (inner_product ? "inner product" : "L2");
  }
  size_t same = 0;
  for (size_t i = 0; i < n; i++) same += nearest[0][i] == nearest[1][i];
  EXPECT_LT(same, n / 2);
}

// The scale of the rows does not matter, down to values whose code step is too small to square in a
// float and up to values whose distances are too large for one: with keys that are all 0, or all
// infinite, a pool would keep the lowest row ids, not the nearest rows.
TEST_P(PipnnHnswBuildTest, TheFirstLinkIsTheNearestRowAtAnyScale) {
  const size_t n = 1000, d = 24;
  const std::vector<float> rows = RowsOfLengthsAround1(n, d, 9, 0.15f);
  for (bool inner_product : {false, true}) {
    faiss::IndexFlat flat(d, inner_product ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
    flat.add(n, rows.data());
    std::vector<float> dist(n * 2);
    std::vector<faiss::idx_t> ids(n * 2);
    flat.search(n, rows.data(), 2, dist.data(), ids.data());
    for (float scale : {1.f, 1e-15f, 1e-18f, 1e-19f, 1e-20f, 1e15f, 1e17f, 1e18f}) {
      std::vector<float> x(rows);
      for (auto& v : x) v *= scale;
      LayerParams params;
      params.degree = 32;
      params.top_fanout = 16;
      params.candidates = 4;
      params.inner_product = inner_product;
      params.check_rows = true;
      params.seed = 5;
      params.threads = 4;
      LayerGraph graph;
      LayerStats stats;
      ASSERT_EQ(BuildLayer(*k_, x.data(), n, d, params, &graph, &stats), LayerResult::kBuilt);
      size_t first = 0;
      for (size_t i = 0; i < n; i++) {
        first +=
            graph.links[i * 32] == (ids[i * 2] == faiss::idx_t(i) ? ids[i * 2 + 1] : ids[i * 2]);
      }
      EXPECT_GE(first, n * 95 / 100) << (inner_product ? "inner product" : "L2") << " at " << scale;
    }
  }
}

// Lengths that spread more than kMaxLengthSpread end an inner product build before it encodes a
// row. By L2 they do not matter, and zero rows do not count.
TEST_P(PipnnHnswBuildTest, LeavesInnerProductRowsOfUnevenLengthsToTheCaller) {
  const size_t n = 6000, d = 24;
  for (float spread : {0.3f, 0.4f}) {  // 17.3% and 23.1%
    std::vector<float> x = RowsOfLengthsAround1(n, d, 4, spread);
    std::fill_n(x.begin() + 100 * d, 300 * d, 0.f);
    for (bool inner_product : {true, false}) {
      SCOPED_TRACE("spread " + std::to_string(spread) + " ip " + std::to_string(inner_product));
      const bool uneven = inner_product && spread / std::sqrt(3.f) > kMaxLengthSpread;
      faiss::HNSW graph = EmptyGraph(16, 40);
      graph.is_similarity = inner_product;
      HnswPipnnStats stats;
      EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 48, 8, inner_product}, &graph, &stats),
                uneven ? HnswPipnnResult::kUnevenLengths : kBuilt);
      if (uneven) {
        EXPECT_EQ(stats.level0.pair_steps, 0.0);
        EXPECT_EQ(stats.level0.blocks, 0u);
      }
      EXPECT_NEAR(stats.level0.length_spread, inner_product ? spread / std::sqrt(3.f) : 0, 0.005);
    }
  }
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
    ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {12, 10, threads}, &graph, &stats), kBuilt);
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

// The graph of a build, pinned down link for link: rows with repeats, a pool under and a pool over
// the level-0 degree, several levels. The hashes were recorded when the code range came to hold
// every row. A change that means to alter the graph replaces them. The kernels are exact, so levels
// with codes of as many bits build the same graph.
TEST_P(PipnnHnswBuildTest, TheGraphIsPinnedDown) {
  const size_t n = 12000, d = 24;
  const int M = 8;
  std::vector<float> x = IntegerRows(n, d, 20261226);
  for (size_t i = 100; i < n; i += 97) std::copy_n(&x[(i - 50) * d], d, &x[i * d]);
  struct Case {
    int fanout, candidates;
    uint64_t hash_8_bits, hash_7_bits;
  };
  for (const Case& c : {Case{12, 10, 0xfc32039399f9b141ull, 0xc70db638af129b5bull},
                        Case{48, 40, 0xd0c9a8b7d36c152full, 0x8df5e0b698e44508ull}}) {
    SCOPED_TRACE("fanout " + std::to_string(c.fanout));
    faiss::HNSW graph = EmptyGraph(M, 40);
    HnswPipnnStats stats;
    ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {c.fanout, c.candidates, 4}, &graph, &stats),
              kBuilt);
    ASSERT_GE(graph.max_level, 2);
    EXPECT_GT(stats.level0.copies, 100u);
    EXPECT_EQ(GraphHash(graph), k_->bits == 8 ? c.hash_8_bits : c.hash_7_bits)
        << std::hex << GraphHash(graph);
  }
}

// Whatever the width of a row: the 512-bit kernels read it in steps of 128 and 64 bytes and a rest,
// the AVX2 ones in steps of 64 and 32.
TEST(PipnnHnswBuildLevelsTest, The7BitKernelsBuildTheSameGraph) {
  const Int8Kernels *wide = KernelsFor("avx512bw"), *narrow = KernelsFor("avx2");
  if (wide == nullptr) GTEST_SKIP() << "NOT TESTED: this CPU has no avx512bw";
  const size_t n = 5000;
  for (size_t d : {9, 100, 200, 768}) {
    for (bool inner_product : {false, true}) {
      // Equal distances are common between rows of small integers.
      const std::vector<float> x =
          inner_product ? RowsOfLengthsAround1(n, d, 9, 0.15f) : IntegerRows(n, d, d);
      SCOPED_TRACE("d=" + std::to_string(d) + (inner_product ? " inner product" : " L2"));
      HnswPipnnParams params{24, 24, 4};
      params.inner_product = inner_product;
      HnswPipnnStats stats;
      faiss::HNSW a = EmptyGraph(8, 40), b = EmptyGraph(8, 40);
      const HnswPipnnResult result = BuildHnswGraph(*narrow, x.data(), n, d, params, &a, &stats);
      ASSERT_EQ(BuildHnswGraph(*wide, x.data(), n, d, params, &b, &stats), result);
      EXPECT_EQ(result, kBuilt);
      EXPECT_EQ(GraphHash(a), GraphHash(b));
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Levels, PipnnHnswBuildTest,
                         ::testing::Values("avx512vnni", "avx512bw", "avx2", "dotprod"));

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
  ASSERT_TRUE(EncodeRows(*k_, x.data(), n, d, 4, &rows));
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

// Rows on a line, 3 links each: 0 to 3 in reach with only row 3 having a free slot, 4 and 5 not,
// and row 5 links row 4. Row 5 gets the slot. Row 4 finds all lists near it full, and then row 5,
// which has a slot and links it already.
TEST_F(PipnnHnswBuildBestKernelsTest, RepairLinksNoRowTwice) {
  const std::vector<float> x = {1, 2, 3, 10, 0, 11};
  const size_t n = x.size();
  Rows8 rows;
  ASSERT_TRUE(EncodeRows(*k_, x.data(), n, 1, 4, &rows));
  std::vector<int32_t> links = {1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, -1, -1, -1, -1, 4, -1, -1};
  LinkRows(*k_, rows, {4, 5}, {4, 5}, 0, 8, 4, LinkLists{links.data(), nullptr, 3});
  const std::vector<int32_t> want = {1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 5, 0, -1, -1, 4, 3, -1};
  EXPECT_EQ(links, want);
}

// Ten islands of 8 rows, each far tighter than its distance to anything else: nearly every
// candidate of an island row is in its island, no row outside links into it, and a walk from the
// entry point misses all 80. (Larger islands have rows that many link, and are linked to the others
// for that.) The repair links one row of each the way insertion links a row, and a walk reaches
// them all.
TEST_P(PipnnHnswBuildTest, RepairReachesRowsThePoolsLeftOut) {
  const size_t n = 8000, d = 24, island = 8, islands = 10;
  const int M = 8;
  std::vector<float> x = ClusteredRows(n, d, 5);
  std::mt19937 rng(55);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<size_t> island_rows;
  for (size_t k = 0; k < islands; k++) {
    std::vector<float> center(d);
    for (auto& c : center) c = 3 * g(rng);
    for (size_t i = 0; i < island; i++) {
      const size_t row = 500 + k * 700 + i * 7;
      island_rows.push_back(row);
      for (size_t j = 0; j < d; j++) x[row * d + j] = center[j] + 1e-3f * g(rng);
    }
  }
  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  EXPECT_GE(stats.unreached_rows, (islands - 2) * island);
  EXPECT_LE(stats.unreached_rows, n / kMaxUnreachedShare);
  EXPECT_GE(stats.repaired_rows, stats.unreached_rows / island);
  EXPECT_LT(stats.repaired_rows, stats.unreached_rows) << "one row of an island is enough";
  EXPECT_EQ(CountUnreached(graph, n), 0u);
  EXPECT_EQ(stats.unreached_after_repair, 0u);

  // A search is not a walk: it follows the nearest rows only, and an island hangs on the few links
  // the repair's insertions left in rows around it. Most islands are found here.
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
                   (size_t(id) - 500) / 700 == (row - 500) / 700;
    }
  }
  EXPECT_GE(in_island, islands * island * island * 7 / 10);
}

// The same for rows compared by inner product: unit rows here, so that an island is what is closest
// to its rows. The other rows all lean to one side, which leaves the islands far from them. The
// repair searches and links by inner product, and leaves the graph set up for it.
TEST_P(PipnnHnswBuildTest, RepairLinksInnerProductRows) {
  const size_t n = 8000, d = 24, island = 8, islands = 10;
  const int M = 8;
  std::vector<float> x = ClusteredRows(n, d, 5);
  for (auto& v : x) v += 1;
  std::mt19937 rng(55);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<int> island_of(n, -1);
  for (size_t k = 0; k < islands; k++) {
    std::vector<float> center(d);
    for (auto& c : center) c = g(rng);
    for (size_t i = 0; i < island; i++) {
      const size_t row = 500 + k * 700 + i * 7;
      island_of[row] = int(k);
      for (size_t j = 0; j < d; j++) x[row * d + j] = center[j] + 1e-3f * g(rng);
    }
  }
  faiss::fvec_renorm_L2(d, n, x.data());
  faiss::HNSW graph = EmptyGraph(M, 40);
  graph.is_similarity = true;
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, 8, true}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  EXPECT_TRUE(graph.is_similarity);
  EXPECT_GT(stats.unreached_rows, 0u);
  EXPECT_GT(stats.repaired_rows, 0u);
  EXPECT_EQ(CountUnreached(graph, n), 0u);
  // The rows that lead to an island are among its nearest outside: linked by the largest products.
  faiss::IndexFlatIP flat(d);
  flat.add(n, x.data());
  std::vector<std::vector<faiss::idx_t>> nearest(islands, std::vector<faiss::idx_t>(200));
  std::vector<float> products(200);
  for (size_t k = 0; k < islands; k++) {
    flat.search(1, &x[(500 + k * 700) * d], 200, products.data(), nearest[k].data());
  }
  size_t near = 0, far = 0;
  for (size_t i = 0; i < n; i++) {
    size_t begin, end;
    graph.neighbor_range(i, 0, &begin, &end);
    for (size_t j = begin; j < end && graph.neighbors[j] >= 0; j++) {
      const int k = island_of[graph.neighbors[j]];
      if (k < 0 || island_of[i] == k) continue;
      (std::count(nearest[k].begin(), nearest[k].end(), faiss::idx_t(i)) > 0 ? near : far)++;
    }
  }
  EXPECT_GT(near, 0u);
  EXPECT_LE(far, near) << near << " links into the islands from the rows nearest to them";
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
    const size_t n = c.n, d = 24, island = 8;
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
    for (auto& v : center) v = 8 * g(rng);
    std::vector<size_t> island_rows;
    for (size_t i = 0; i < island; i++) {
      const size_t row = (entry + i * 7) % n;
      island_rows.push_back(row);
      for (size_t j = 0; j < d; j++) all[row * d + j] = center[j] + 1e-3f * g(rng);
    }

    faiss::HNSW graph = EmptyGraph(c.M, 40);
    HnswPipnnStats stats;
    ASSERT_EQ(BuildHnswGraph(*k_, all.data(), n, d, {48, 24, 8}, &graph, &stats), kBuilt);
    ExpectValidGraph(graph, n);
    if (HasFatalFailure()) return;
    // The island, give or take a row, not the 7,990 rows the entry point's own walk misses.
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
    EXPECT_GE(in_island, island * island * 9 / 10);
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
  for (size_t k = 0; k < 8; k++) {
    std::vector<float> center(d);
    for (auto& v : center) v = 3 * g(rng);
    for (size_t i = 0; i < 8; i++) {
      const size_t row = 1000 + k * 600 + i * 7;
      for (size_t j = 0; j < d; j++) x[row * d + j] = center[j] + 1e-3f * g(rng);
    }
  }
  for (size_t i = 100; i < n; i += 97) std::copy_n(&x[(i - 50) * d], d, &x[i * d]);
  const HnswPipnnParams params{48, 24, 4};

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
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, 8}, &graph, &stats),
            HnswPipnnResult::kTooManyUnreached);
  EXPECT_GT(stats.unreached_rows, n / 2);
  EXPECT_EQ(stats.repaired_rows, 0u);
  // The rows are far enough apart for the codes: this is not what the code check is for.
  EXPECT_GT(stats.level0.pair_steps, kMinPairSteps);
}

// Between one row in 64 and one in 32 out of reach it matters how: short rows that no row links by
// inner product get a link each, a group that is cut off from the rest is a sign of blocks that
// don't connect the data.
TEST_P(PipnnHnswBuildTest, LinksRowsThatAreAloneAndGivesUpGroupsCutOff) {
  const size_t n = 12000, d = 24;
  std::vector<float> x = RowsOfLengthsAround1(n, d, 4, 0.14f);
  HnswPipnnParams params{48, 24, 8};
  params.inner_product = true;
  faiss::HNSW graph = EmptyGraph(8, 40);
  HnswPipnnStats stats;
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, params, &graph, &stats), kBuilt);
  EXPECT_GT(stats.unreached_rows, n / 64);
  EXPECT_LT(stats.unreached_rows, n / 32);
  EXPECT_LT(stats.unreached_after_repair, n / 200);

  // 240 tight clusters of 50 rows, a few of which no other cluster links: as many rows, by L2.
  x = ClusteredRows(n, d, 7, 240, 0.006f);
  graph = EmptyGraph(8, 40);
  stats = HnswPipnnStats();
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, 8}, &graph, &stats),
            HnswPipnnResult::kTooManyUnreached);
  EXPECT_GT(stats.unreached_rows, n / 64);
  EXPECT_LT(stats.unreached_rows, n / 32);
  EXPECT_EQ(stats.repaired_rows, 0u);
}

// The same islands among so many rows that a sample is built first: it falls apart like the whole,
// and the whole build does not start. With one row less there is no sample. Rows that are no
// islands pass the sample and are built.
TEST_F(PipnnHnswBuildBestKernelsTest, ASampleShowsBeforehandThatRowsEndUpOutOfReach) {
  const size_t n = 98304, d = 16;
  std::vector<float> x = ClusteredRows(n, d, 5, 20, 1e-3f);
  double sampled = 0;
  for (int threads : {1, 3}) {
    faiss::HNSW graph = EmptyGraph(8, 40);
    HnswPipnnStats stats;
    EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {12, 16, threads}, &graph, &stats),
              HnswPipnnResult::kTooManyUnreached);
    EXPECT_GT(stats.sample_unreached, 0.5);
    EXPECT_EQ(stats.sampled_rows, n / 16);
    EXPECT_EQ(stats.level0.blocks, 0u) << "the whole build has not started";
    if (threads == 1) sampled = stats.sample_unreached;
    EXPECT_EQ(stats.sample_unreached, sampled) << "the same whatever the thread count";
  }
  {
    faiss::HNSW graph = EmptyGraph(8, 40);
    HnswPipnnStats stats;
    EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n - 1, d, {6, 8, 1}, &graph, &stats),
              HnswPipnnResult::kTooManyUnreached);
    EXPECT_EQ(stats.sample_unreached, 0.0);
    EXPECT_GT(stats.level0.blocks, 0u);
    EXPECT_GT(stats.unreached_rows, n / 2);
  }
  x = ClusteredRows(n, d, 5);
  faiss::HNSW graph = EmptyGraph(8, 40);
  HnswPipnnStats stats;
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {12, 16, 1}, &graph, &stats), kBuilt);
  EXPECT_LT(stats.sample_unreached, 1.0 / 8);

  // A sample is no larger for more rows than it takes to tell.
  const size_t many = 1200000;
  x = ClusteredRows(many, 4, 5, 20, 1e-3f);
  graph = EmptyGraph(8, 40);
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), many, 4, {12, 16, 3}, &graph, &stats),
            HnswPipnnResult::kTooManyUnreached);
  EXPECT_EQ(stats.sampled_rows, 65536u);
}

// Unit rows of very uneven lengths around one shared coordinate: the one code range has to reach
// the few long rows, the coordinates of the others, a hundredth as long, round to the same step
// or the next, and most rows share most of their codes. Found from the codes, before any block is
// built.
TEST_F(PipnnHnswBuildBestKernelsTest, GivesUpRowsItsCodesCannotTellApart) {
  const size_t n = 8000, d = 33;
  const std::vector<float> x = UnevenLengthRows(n, d, 9);
  faiss::HNSW graph = EmptyGraph(8, 40);
  HnswPipnnStats stats;
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, 8}, &graph, &stats),
            HnswPipnnResult::kCoarseCodes);
  EXPECT_GT(stats.level0.pair_steps, 0.0);
  EXPECT_LT(stats.level0.pair_steps, kMinPairSteps);
  EXPECT_EQ(stats.level0.blocks, 0u);
  // The same directions at one length are rows like any others.
  std::vector<float> spread(n * (d - 1));
  for (size_t i = 0; i < n; i++) {
    float norm = 0;
    for (size_t j = 0; j + 1 < d; j++) norm += x[i * d + j] * x[i * d + j];
    norm = std::sqrt(norm);
    for (size_t j = 0; j + 1 < d; j++) spread[i * (d - 1) + j] = x[i * d + j] / norm;
  }
  graph = EmptyGraph(8, 40);
  EXPECT_EQ(BuildHnswGraph(*k_, spread.data(), n, d - 1, {48, 24, 8}, &graph, &stats), kBuilt);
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
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, 8}, &graph, &stats), kBuilt);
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
  EXPECT_GT(found, probes * 90 / 100);
  // All of the 100 nearest to a zero row are zero rows.
  index.hnsw.efSearch = 200;
  const std::vector<float> zero(d, 0.f);
  std::vector<float> dist(100);
  std::vector<faiss::idx_t> ids(100);
  index.search(1, zero.data(), 100, dist.data(), ids.data());
  EXPECT_EQ(std::count(dist.begin(), dist.end(), 0.f), 100);
}

// One zero row in ten, as embeddings that failed leave them in a cosine column. All zero rows are
// as far from a query as one another: a search that comes by one can fill its result list with them
// and end. With zero rows on the upper levels, where searches start, a third to a half of the
// neighbors were lost here at any list under a few thousand.
TEST_P(PipnnHnswBuildTest, SearchesPassManyCopiesOfARow) {
  const size_t n = 12000, d = 24, nq = 200;
  const int M = 16;
  std::vector<float> x = ClusteredRows(n + nq, d, 6);
  faiss::fvec_renorm_L2(d, n + nq, x.data());
  const std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);
  for (size_t i = 0; i < n; i += 10) std::fill_n(&x[i * d], d, 0.f);
  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 48, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  EXPECT_EQ(stats.level0.copies, n / 10 - 1);
  EXPECT_EQ(CountUnreached(graph, n), 0u);
  for (size_t i = 0; i < n; i += 10) EXPECT_EQ(graph.levels[i], 1) << "zero row " << i;
  for (int ef : {16, 64}) {
    faiss::IndexHNSWFlat inserted(int(d), M);
    inserted.hnsw.efConstruction = 40;
    inserted.add(n, x.data());
    const double inserted_recall = Recall(x, d, inserted.hnsw, M, queries, ef);
    const double recall = Recall(x, d, graph, M, queries, ef);
    EXPECT_GT(recall, ef == 16 ? 0.8 : 0.95) << "ef " << ef << " insertion " << inserted_recall;
    EXPECT_GT(recall, inserted_recall - 0.02) << "ef " << ef << " insertion " << inserted_recall;
  }
}

// Unit rows in all directions and one zero row in a hundred, in an index searched by inner product
// as quantized cosine columns are: by L2 the zero row is at distance 1 from every row and the next
// one farther, so that every row linked it and dropped all others for it.
TEST_P(PipnnHnswBuildTest, ZeroRowsAreFarByInnerProduct) {
  const size_t n = 12000, d = 64, nq = 200;
  const int M = 16;
  const auto kIp = faiss::METRIC_INNER_PRODUCT;
  std::mt19937 rng(3);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> x((n + nq) * d);
  for (auto& v : x) v = g(rng);
  faiss::fvec_renorm_L2(d, n + nq, x.data());
  const std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);
  for (size_t i = 0; i < n; i += 100) std::fill_n(&x[i * d], d, 0.f);
  faiss::IndexHNSWFlat inserted(int(d), M, kIp);
  inserted.hnsw.efConstruction = 40;
  inserted.add(n, x.data());
  faiss::HNSW graph(inserted.hnsw);
  graph.reset();
  ASSERT_TRUE(graph.is_similarity);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 48, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  EXPECT_GT(stats.found_share, 0.8);  // of 100 rows
  const double inserted_recall = Recall(x, d, inserted.hnsw, M, queries, 64, kIp);
  EXPECT_GT(Recall(x, d, graph, M, queries, 64, kIp), inserted_recall - 0.02)
      << "insertion " << inserted_recall;
}

// The finished graph is searched for some of its rows before it is taken, and given up if too few
// are found: a graph can be of one piece and still lead no search anywhere.
TEST_P(PipnnHnswBuildTest, SearchesTheFinishedGraph) {
  const size_t n = 6000, d = 24;
  std::vector<float> x = ClusteredRows(n, d, 5);
  std::fill_n(x.begin(), 20 * d, 0.f);  // zero rows and copies are not looked for
  for (bool inner_product : {false, true}) {
    if (inner_product) faiss::fvec_renorm_L2(d, n, x.data());
    HnswPipnnParams params{48, 48, 8, inner_product};
    faiss::HNSW graph = EmptyGraph(16, 40);
    graph.is_similarity = inner_product;
    HnswPipnnStats stats;
    EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, params, &graph, &stats), kBuilt);
    EXPECT_GT(stats.found_share, 0.85);  // of 100 rows
    EXPECT_LE(stats.found_share, 1.0);
    params.min_found_share = 1.01;
    graph = EmptyGraph(16, 40);
    graph.is_similarity = inner_product;
    EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, params, &graph, &stats),
              HnswPipnnResult::kRowsNotFound);
  }
}

// Every copy of a row is an answer of its own: rows get deleted, and filters pass some rows only.
// The one copy a filter passes is found wherever it is in the order, and so are the copies left
// when those before them are deleted. Every row 20 times, and 100 or 700 rows with the content of
// row 7 and every other row alone.
TEST_P(PipnnHnswBuildTest, FindsAnyCopyThroughAFilter) {
  const size_t n = 10000, d = 24;
  const int M = 16;
  for (const int times : {20, 100, 700}) {
    const bool all_repeated = times == 20;
    SCOPED_TRACE((all_repeated ? "every row " : "one row ") + std::to_string(times) + " times");
    std::vector<float> x = ClusteredRows(n, d, 6);
    std::vector<faiss::idx_t> same;
    if (all_repeated) {
      for (size_t i = n / 20; i < n; i++) std::copy_n(&x[(i % (n / 20)) * d], d, &x[i * d]);
      for (size_t i = 7; i < n; i += n / 20) same.push_back(faiss::idx_t(i));
    } else {
      const size_t step = n / times;
      for (int c = 1; c < times; c++) std::copy_n(&x[7 * d], d, &x[(7 + c * step) * d]);
      for (int c = 0; c < times; c++) same.push_back(faiss::idx_t(7 + c * step));
    }
    faiss::HNSW graph = EmptyGraph(M, 40);
    HnswPipnnStats stats;
    ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 48, 8}, &graph, &stats), kBuilt);
    ExpectValidGraph(graph, n);
    if (HasFatalFailure()) return;
    EXPECT_EQ(CountUnreached(graph, n), 0u);
    // One row of the content is above level 0 at most.
    EXPECT_LE(std::count_if(same.begin(), same.end(), [&](auto i) { return graph.levels[i] > 1; }),
              1);
    faiss::IndexHNSWFlat index(int(d), M);
    index.storage->add(n, x.data());
    index.ntotal = n;
    index.hnsw = std::move(graph);
    faiss::SearchParametersHNSW params;
    params.efSearch = times > 100 ? 64 : 32;
    size_t found = 0;
    for (faiss::idx_t id : same) {
      faiss::IDSelectorBatch only(1, &id);
      params.sel = &only;
      float dist;
      faiss::idx_t got;
      index.search(1, &x[size_t(id) * d], 1, &dist, &got, &params);
      found += got == id;
    }
    EXPECT_EQ(found, same.size());
    // The first half deleted.
    faiss::IDSelectorBatch deleted(same.size() / 2, same.data());
    faiss::IDSelectorNot rest(&deleted);
    params.sel = &rest;
    std::vector<float> dist(10);
    std::vector<faiss::idx_t> ids(10);
    index.search(1, &x[7 * d], 10, dist.data(), ids.data(), &params);
    EXPECT_EQ(std::count(dist.begin(), dist.end(), 0.f), 10);
  }
}

// 30 rows 100 times each, off to the side of the others: no near row has a slot left for some of
// them, and a walk misses each such row with its 99 copies. The copies come back with it. Counted
// one by one they were more than a graph may miss, and it was given up.
TEST_P(PipnnHnswBuildTest, CopiesComeBackWithTheirRow) {
  const size_t n = 12000, d = 64, contents = 30, times = 100;
  std::mt19937 rng(1);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> x(n * d);
  for (auto& v : x) v = g(rng);
  std::vector<size_t> rows(n);
  for (size_t i = 0; i < n; i++) rows[i] = i;
  std::shuffle(rows.begin(), rows.end(), rng);
  for (size_t k = 0; k < contents; k++) {
    float* first = &x[rows[k * times] * d];
    for (size_t j = 0; j < d; j++) first[j] *= 5;
    for (size_t c = 1; c < times; c++) std::copy_n(first, d, &x[rows[k * times + c] * d]);
  }
  faiss::HNSW graph = EmptyGraph(8, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 32, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  EXPECT_GT(stats.unreached_rows, 0u);
  EXPECT_LE(stats.repaired_rows, 2 * stats.unreached_rows);
  EXPECT_EQ(CountUnreached(graph, n), 0u);
}

// 1 row in 1000 is all but one coordinate. With these rows clipped they seemed close to all others:
// the links of the whole graph led to them, and it fell apart.
TEST_P(PipnnHnswBuildTest, KeepsRowsThatAreAllButOneCoordinateApart) {
  const size_t n = 10000, d = 64, nq = 200;
  const int M = 16;
  std::mt19937 rng(4);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> x((n + nq) * d);
  for (auto& v : x) v = g(rng);
  for (bool unit : {false, true}) {
    SCOPED_TRACE(unit);
    if (unit) faiss::fvec_renorm_L2(d, n + nq, x.data());
    const std::vector<float> queries(x.begin() + n * d, x.end());
    std::vector<float> rows(x.begin(), x.begin() + n * d);
    for (size_t i = 0; i < n; i += 1000) {
      float* row = &rows[i * d];
      const float length = std::sqrt(faiss::fvec_norm_L2sqr(row, d));
      for (size_t j = 0; j < d; j++) row[j] *= 0.05f;
      row[i / 1000] = length;
    }
    faiss::HNSW graph = EmptyGraph(M, 64);
    HnswPipnnStats stats;
    ASSERT_EQ(BuildHnswGraph(*k_, rows.data(), n, d, {48, 48, 8}, &graph, &stats), kBuilt);
    ExpectValidGraph(graph, n);
    if (HasFatalFailure()) return;
    faiss::IndexHNSWFlat inserted(int(d), M);
    inserted.hnsw.efConstruction = 64;
    inserted.add(n, rows.data());
    auto links_to_them = [&](const faiss::HNSW& hnsw) {
      return std::count_if(hnsw.neighbors.begin(), hnsw.neighbors.end(),
                           [](int32_t v) { return v >= 0 && v % 1000 == 0; });
    };
    EXPECT_LE(links_to_them(graph), 3 * links_to_them(inserted.hnsw) + 100);
    const double recall = Recall(rows, d, inserted.hnsw, M, queries);
    EXPECT_GT(Recall(rows, d, graph, M, queries), recall - 0.03) << "insertion " << recall;
  }
}

// Rows that reach a hundred thousand times farther than the others leave those one code each. The
// build is given up, before the first block.
TEST_P(PipnnHnswBuildTest, GivesUpWhereAFewRowsTakeUpTheCodeRange) {
  const size_t n = 12000, d = 32;
  std::mt19937 rng(2);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> x(n * d);
  for (auto& v : x) v = g(rng);
  for (size_t i = 0; i < 20 * 600 * d; i += 600 * d) {
    for (size_t j = 0; j < d; j++) x[i + j] *= 1e5f;
  }
  faiss::HNSW graph = EmptyGraph(8, 40);
  HnswPipnnStats stats;
  EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 48, 8}, &graph, &stats),
            HnswPipnnResult::kCoarseCodes);
}

// Rows in 50 groups far from one another, the largest 1000 times the smallest: with the rows of a
// group closer to one another than to any other row, only the upper levels lead a search from group
// to group.
std::vector<float> GroupsFarApart(size_t n, size_t d, int seed) {
  constexpr size_t kGroups = 50;
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> centers(kGroups * d);
  for (auto& c : centers) c = 3 * g(rng);
  std::vector<double> share(kGroups);
  for (size_t k = 0; k < kGroups; k++) share[k] = std::pow(1000.0, double(k) / (kGroups - 1));
  std::discrete_distribution<int> draw(share.begin(), share.end());
  std::vector<float> x(n * d);
  for (size_t i = 0; i < n; i++) {
    const float* c = &centers[size_t(draw(rng)) * d];
    for (size_t j = 0; j < d; j++) x[i * d + j] = c[j] + 0.5f * g(rng);
  }
  return x;
}

// Upper levels built from blocks of near rows, as level 0 is, left one search in ten in the wrong
// group, whatever the length of its list: the candidates of a block are all from one group.
TEST_P(PipnnHnswBuildTest, UpperLevelsLeadFromGroupToGroup) {
  const size_t n = 20000, d = 128;
  const int M = 32;
  std::vector<float> x = GroupsFarApart(n + 200, d, 8);
  const std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);
  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 64, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  faiss::IndexHNSWFlat inserted(int(d), M);
  inserted.hnsw.efConstruction = 40;
  inserted.add(n, x.data());
  const double inserted_recall = Recall(x, d, inserted.hnsw, M, queries, 128);
  const double recall = Recall(x, d, graph, M, queries, 128);
  EXPECT_GT(recall, 0.94) << "insertion " << inserted_recall;
  EXPECT_GT(recall, inserted_recall - 0.02) << "insertion " << inserted_recall;
}

// Groups of about 100 rows, a hundred times narrower than they are apart, and a search for each of
// a sample of rows: in a graph of near rows only, one in six to nine ended in the wrong group, with
// no link out of it. The rows of level 1 link their neighbors there on level 0 as well.
TEST_P(PipnnHnswBuildTest, SearchesLeaveTheWrongGroup) {
  const size_t n = 20000, d = 128;
  const int M = 32;
  const std::vector<float> x = ClusteredRows(n, d, 8, n / 100, 0.01f / std::sqrt(8.f));
  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {72, 109, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  size_t with_long_links = 0;
  for (size_t i = 0; i < n; i++) {
    if (graph.levels[i] < 2) continue;
    size_t begin, end;
    graph.neighbor_range(i, 0, &begin, &end);
    with_long_links +=
        std::any_of(&graph.neighbors[begin], &graph.neighbors[begin] + (end - begin),
                    [&](int32_t v) { return v >= 0 && size_t(v) % (n / 100) != i % (n / 100); });
  }
  EXPECT_GT(with_long_links, 300u) << "of about 600 rows on level 1";
  faiss::IndexHNSWFlat index(int(d), M);
  index.storage->add(n, x.data());
  index.ntotal = n;
  index.hnsw = std::move(graph);
  index.hnsw.efSearch = 128;
  size_t found = 0, tried = 0;
  for (size_t i = 0; i < n; i += 7, tried++) {
    float dist;
    faiss::idx_t id;
    index.search(1, &x[i * d], 1, &dist, &id);
    found += id == faiss::idx_t(i);
  }
  EXPECT_GE(found, tried * 95 / 100);
}

// Groups with noise in all of 256 dimensions and rows of lengths that spread 15%, by L2: the short
// rows of a group are near to all others, every list leads to them, and none of them out of the
// group. One search in seven that started in a wrong group stayed there.
TEST_P(PipnnHnswBuildTest, HubsLeadOutOfTheirGroup) {
  const size_t n = 12000, d = 256, groups = 60, nq = 200;
  const int M = 16;
  std::mt19937 rng(6);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> centers(groups * d), x((n + nq) * d);
  for (auto& c : centers) c = g(rng);
  for (size_t i = 0; i < n + nq; i++) {
    const float* c = &centers[(rng() % groups) * d];
    float square = 0;
    for (size_t j = 0; j < d; j++) {
      x[i * d + j] = c[j] + 0.5f * g(rng);
      square += x[i * d + j] * x[i * d + j];
    }
    const float scale = (1 + 0.15f * g(rng)) / std::sqrt(square);
    for (size_t j = 0; j < d; j++) x[i * d + j] *= scale;
  }
  const std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);
  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 54, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  EXPECT_EQ(CountUnreached(graph, n), 0u);
  EXPECT_GT(Recall(x, d, graph, M, queries, 32), 0.93);
}

// The links InsertLayer gives, on one thread or several: whole graphs of the size of these tests
// have upper levels too small for a second thread.
TEST_P(PipnnHnswBuildTest, AnInsertedLayerIsTheSameWhateverTheThreadCount) {
  const size_t n = 3000, d = 33;
  std::mt19937 rng(8);
  for (bool inner_product : {false, true}) {
    const std::vector<float> x = RowsOfLengthsAround1(n, d, 8, 0.1f);
    std::vector<int32_t> order(n);
    for (size_t i = 0; i < n; i++) order[i] = int32_t(i);
    std::shuffle(order.begin(), order.end(), rng);
    Rows8 codes;
    ASSERT_TRUE(EncodeRows(*k_, x.data(), n, d, 4, &codes));
    if (inner_product) ASSERT_TRUE(UseInnerProduct(x.data(), 4, &codes));
    InsertParams params;
    params.degree = 16;
    params.ef = 40;
    LayerGraph reference;
    for (int threads : {1, 7}) {
      params.threads = threads;
      LayerGraph graph;
      InsertLayer(*k_, codes, order, params, &graph);
      if (threads > 1) {
        EXPECT_TRUE(SameLinks(graph, reference));
        continue;
      }
      reference = std::move(graph);
    }
    // Each row links others, once each, and nearly every one the row nearest to it.
    faiss::IndexFlat flat(d, inner_product ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
    flat.add(n, x.data());
    std::vector<float> dist(n * 2);
    std::vector<faiss::idx_t> ids(n * 2);
    flat.search(n, x.data(), 2, dist.data(), ids.data());
    size_t nearest = 0;
    for (size_t i = 0; i < n; i++) {
      const int32_t* links = reference.links.get() + i * 16;
      ASSERT_GE(links[0], 0) << "row " << i << " has no link";
      std::set<int32_t> seen;
      for (int j = 0; j < 16 && links[j] >= 0; j++) {
        ASSERT_TRUE(links[j] != int32_t(i) && seen.insert(links[j]).second) << "row " << i;
      }
      nearest += seen.count(int32_t(ids[i * 2] == faiss::idx_t(i) ? ids[i * 2 + 1] : ids[i * 2]));
    }
    EXPECT_GE(nearest, n * 9 / 10) << (inner_product ? "inner product" : "L2");
  }
}

// Rows shifted by one vector are the same rows to a build that codes them around their center.
// Coded without it the shifted rows here would be a few code steps apart, their codes spent on a
// shift that spans 10,000 where a row spans 80, and the build gave them up.
TEST_F(PipnnHnswBuildBestKernelsTest, RowsShiftedByOneVectorBuildTheSameGraph) {
  // Integers in pairs x, -x, and a shift of integers: the center and every difference of two
  // values are exact, and the layer has, link for link, the links of the unshifted rows.
  {
    const size_t n = 8000, d = 24;
    const std::vector<float> half = IntegerRows(n / 2, d, 20261227);
    std::vector<float> x(n * d);
    for (size_t i = 0; i < n / 2; i++) {
      for (size_t j = 0; j < d; j++) {
        x[2 * i * d + j] = half[i * d + j];
        x[(2 * i + 1) * d + j] = -half[i * d + j];
      }
    }
    std::vector<float> shifted = x;
    std::mt19937 rng(5);
    for (size_t j = 0; j < d; j++) {
      const float shift = float(int(rng() % 10001) - 5000);
      for (size_t i = 0; i < n; i++) shifted[i * d + j] += shift;
    }
    LayerParams params;
    params.degree = 16;
    params.top_fanout = 8;
    params.candidates = 16;
    params.check_rows = true;
    params.seed = 5;
    params.threads = 4;
    LayerGraph graph, shifted_graph;
    LayerStats stats, shifted_stats;
    ASSERT_EQ(BuildLayer(*k_, x.data(), n, d, params, &graph, &stats), LayerResult::kBuilt);
    ASSERT_EQ(BuildLayer(*k_, shifted.data(), n, d, params, &shifted_graph, &shifted_stats),
              LayerResult::kBuilt);
    EXPECT_GT(stats.pair_steps, 2.0 * kMinPairSteps);
    EXPECT_EQ(shifted_stats.pair_steps, stats.pair_steps);
    EXPECT_TRUE(SameLinks(shifted_graph, graph));
  }

  // Any other rows: the center of the shifted rows rounds where that of the unshifted does not,
  // a code here and there falls on the other side of a step, and the graphs differ in a few links
  // in a hundred (3 with 8-bit codes, 11 with 7-bit ones). They are as far apart in code steps
  // and search as well.
  const size_t n = 12000, d = 24, nq = 200;
  const int M = 8;
  std::vector<float> x = ClusteredRows(n + nq, d, 3);
  std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);
  std::vector<float> shifted = x, shifted_queries = queries;
  std::mt19937 rng(5);
  std::uniform_real_distribution<float> shift(-1000.f, 1000.f);
  for (size_t j = 0; j < d; j++) {
    const float by = shift(rng);
    for (size_t i = 0; i < n; i++) shifted[i * d + j] += by;
    for (size_t i = 0; i < nq; i++) shifted_queries[i * d + j] += by;
  }
  faiss::HNSW graph = EmptyGraph(M, 40), shifted_graph = EmptyGraph(M, 40);
  HnswPipnnStats stats, shifted_stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {24, 16, 8}, &graph, &stats), kBuilt);
  ASSERT_EQ(BuildHnswGraph(*k_, shifted.data(), n, d, {24, 16, 8}, &shifted_graph, &shifted_stats),
            kBuilt);
  EXPECT_NEAR(shifted_stats.level0.pair_steps, stats.level0.pair_steps,
              0.02 * stats.level0.pair_steps);
  ASSERT_EQ(graph.neighbors.size(), shifted_graph.neighbors.size());
  size_t links = 0, same = 0;
  for (size_t i = 0; i < graph.neighbors.size(); i++) {
    links += graph.neighbors[i] >= 0;
    same += graph.neighbors[i] >= 0 && graph.neighbors[i] == shifted_graph.neighbors[i];
  }
  EXPECT_GT(same, links * 4 / 5);
  EXPECT_NEAR(Recall(shifted, d, shifted_graph, M, shifted_queries),
              Recall(x, d, graph, M, queries), 0.02);
}

// Unit rows that share one dominant coordinate, all but a few thousandths of every row: the mean
// row is that coordinate, and coded around it the rows spend the codes on what tells them apart.
// Coded as they are they are 7 code steps apart, where 32 is the least the batch build takes.
TEST_F(PipnnHnswBuildBestKernelsTest, BuildsUnitRowsThatShareADominantCoordinate) {
  const size_t n = 12000, d = 33, nq = 200;
  const int M = 16;
  std::vector<float> x = SharedCoordinateRows(n + nq, d, 9);
  const std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);
  faiss::HNSW graph = EmptyGraph(M, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {48, 24, 8}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  if (HasFatalFailure()) return;
  EXPECT_GT(stats.level0.pair_steps, 2.0 * kMinPairSteps);
  EXPECT_LE(stats.unreached_rows, n / 1000);
  EXPECT_EQ(CountUnreached(graph, n), 0u);

  faiss::IndexHNSWFlat inserted(int(d), M);
  inserted.hnsw.efConstruction = 40;
  inserted.add(n, x.data());
  const double recall = Recall(x, d, graph, M, queries);
  EXPECT_GT(recall, 0.95);
  EXPECT_GT(recall, Recall(x, d, inserted.hnsw, M, queries) - 0.02);
}

// Rows that differ by one large value each, in one of 256 coordinates, over noise in all 1536: that
// value is 1 in 1536 of all values, and a range that left out that share clipped it. Every row then
// looked like the next, well over kMinPairSteps apart by the noise and all within reach,
// and the graph found 4 of 10 neighbors where insertion finds all.
TEST_P(PipnnHnswBuildTest, FindsRowsToldApartByOneValueEach) {
  const size_t n = 4200, d = 1536, nq = 100;
  const int M = 16;
  std::mt19937 rng(3);
  std::normal_distribution<float> noise(0.f, 0.01f);
  std::vector<float> x((n + nq) * d);
  for (auto& v : x) v = noise(rng);
  for (size_t i = 0; i < n + nq; i++) {
    float* row = &x[i * d];
    row[rng() % 256] += 1;
    float norm = 0;
    for (size_t j = 0; j < d; j++) norm += row[j] * row[j];
    for (size_t j = 0; j < d; j++) row[j] /= std::sqrt(norm);
  }
  const std::vector<float> queries(x.begin() + n * d, x.end());
  x.resize(n * d);
  faiss::HNSW graph = EmptyGraph(M, 64);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {24, 32, 8}, &graph, &stats), kBuilt);
  EXPECT_GT(stats.level0.pair_steps, kMinPairSteps);
  EXPECT_GT(Recall(x, d, graph, M, queries), 0.9);
}

TEST_F(PipnnHnswBuildBestKernelsTest, LeavesRowsItCannotEncodeToTheCaller) {
  const size_t n = 6000, d = 20;
  HnswPipnnStats stats;
  for (float bad :
       {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    std::vector<float> x = ClusteredRows(n, d, 7);
    x[4321 * d + 7] = bad;
    faiss::HNSW graph = EmptyGraph(8, 40);
    EXPECT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {12, 24, 4}, &graph, &stats),
              HnswPipnnResult::kUnencodableRows);
  }
  // One row over and over: nothing to link.
  std::vector<float> same(n * d, 0.25f);
  faiss::HNSW graph = EmptyGraph(8, 40);
  EXPECT_EQ(BuildHnswGraph(*k_, same.data(), n, d, {12, 24, 4}, &graph, &stats),
            HnswPipnnResult::kUnencodableRows);
  // Values too far apart for a range.
  std::vector<float> wide = ClusteredRows(n, d, 7);
  for (size_t i = 0; i < n; i++) wide[i * d + i % d] = i % 2 ? 3e38f : -3e38f;
  graph = EmptyGraph(8, 40);
  EXPECT_EQ(BuildHnswGraph(*k_, wide.data(), n, d, {12, 24, 4}, &graph, &stats),
            HnswPipnnResult::kUnencodableRows);
}

// 99 rows in 100 are the zero row. The others, 60 rows with one value each, set the code range by
// themselves: they are few among all rows and all there is among the distinct ones.
TEST_F(PipnnHnswBuildBestKernelsTest, RepeatedRowsDoNotSetTheCodeRange) {
  const size_t n = 6000, d = 20;
  std::vector<float> x(n * d, 0.f);
  for (size_t i = 0; i < n; i += 100) x[i * d + (i / 100) % d] = float(1 + i / 100);
  faiss::HNSW graph = EmptyGraph(8, 40);
  HnswPipnnStats stats;
  ASSERT_EQ(BuildHnswGraph(*k_, x.data(), n, d, {12, 24, 4}, &graph, &stats), kBuilt);
  ExpectValidGraph(graph, n);
  EXPECT_EQ(stats.level0.copies, n - 61);
  EXPECT_EQ(CountUnreached(graph, n), 0u);
  // Most of the 60 are found from among the 5940 rows at one place, but for those whose search ends
  // there.
  // (Insertion loses all of them: the zero rows link each other and nothing else.)
  faiss::IndexHNSWFlat index(int(d), 8);
  index.storage->add(n, x.data());
  index.ntotal = n;
  index.hnsw = std::move(graph);
  index.hnsw.efSearch = 64;
  size_t found = 0;
  for (size_t i = 0; i < n; i += 100) {
    float distance;
    faiss::idx_t id;
    index.search(1, &x[i * d], 1, &distance, &id);
    found += id == faiss::idx_t(i);
  }
  EXPECT_GE(found, 45u);
}

}  // namespace
}  // namespace pipnn
}  // namespace tenann
