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

#include "tenann/index/internal/pipnn/hnsw_pipnn_build.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/impl/DistanceComputer.h"
#include "faiss/impl/HNSW.h"
#include "faiss/impl/VisitedTable.h"
#include "faiss/impl/hnsw/LockVector.h"
#include "tenann/common/logging.h"

namespace tenann {
namespace pipnn {

namespace {

/// Level 0 builds with this seed and level l with kSeed + l: a level's blocks and buckets differ
/// from the others'.
constexpr int64_t kSeed = 1234;
/// A repaired row can be the way into others, so the walk and the repair repeat, at most this
/// often.
constexpr int kRepairRounds = 4;
/// Upper levels are small: a thread per this many rows, so that idle ones don't spin.
constexpr size_t kRowsPerThread = 4096;
/// When the walk from the entry point misses too many rows, the walks from this many other rows
/// are tried. A row drawn from a sound graph is in its bulk 63 times in 64.
constexpr size_t kOtherWalkStarts = 3;

double Seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

LayerParams LayerParamsFor(const HnswPipnnParams& params, const faiss::HNSW& hnsw, int level,
                           size_t rows) {
  LayerParams lp;
  lp.degree = hnsw.nb_neighbors(level);  // 2M at level 0, M above
  lp.top_fanout = params.fanout / 3;
  lp.candidates = params.candidates;
  lp.inner_product = params.inner_product;
  lp.check_rows = level == 0;
  lp.seed = kSeed + level;
  lp.threads =
      level == 0 ? params.threads : std::min<int>(params.threads, int(1 + rows / kRowsPerThread));
  return lp;
}

// The level of every row as HNSW insertion draws them, every link empty, and the first row of the
// top level as the entry point.
void AssignLevels(size_t n, faiss::HNSW* hnsw) {
  hnsw->max_level = hnsw->prepare_level_tab(n);
  for (size_t i = 0; i < n; i++) {
    if (hnsw->levels[i] - 1 == hnsw->max_level) {
      hnsw->entry_point = static_cast<faiss::HNSW::storage_idx_t>(i);
      break;
    }
  }
}

// Writes a layer's links into one level of the HNSW; `ids` are the index rows of the layer's rows
// (all rows if empty). A copy takes the links of its first row, and that row links it, in a free
// slot or else in its last one: a search that reaches the first row finds its copies.
void PutLevel(const LayerGraph& g, int level, const std::vector<int32_t>& ids, int threads,
              faiss::HNSW* hnsw) {
  const size_t n = g.n, R = size_t(g.degree);
  T_CHECK_EQ(hnsw->nb_neighbors(level), g.degree);
  auto id = [&](int32_t i) { return i < 0 || ids.empty() ? i : ids[i]; };
  auto row = [&](size_t i) {
    size_t begin, end;
    hnsw->neighbor_range(id(int32_t(i)), level, &begin, &end);
    return &hnsw->neighbors[begin];
  };
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t i = 0; i < int64_t(n); i++) {
    faiss::HNSW::storage_idx_t* out = row(size_t(i));
    for (size_t j = 0; j < R; j++) out[j] = id(g.links[size_t(i) * R + j]);
  }
  if (g.next_copy.empty()) return;
  for (size_t i = 0; i < n; i++) {
    if (g.links[i * R] < 0) continue;  // a copy, or a row without links
    faiss::HNSW::storage_idx_t* first = row(i);
    for (int32_t c = g.next_copy[i]; c >= 0; c = g.next_copy[c]) {
      faiss::HNSW::storage_idx_t* copy = row(size_t(c));
      std::copy(first, first + R, copy);
      size_t slot = R - 1;
      for (size_t j = 0; j < R; j++) {
        if (first[j] < 0) {
          slot = j;
          break;
        }
      }
      first[slot] = id(c);
    }
  }
}

// Every level above 0 is a layer of its own over the rows on it.
LayerResult BuildUpperLevels(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                             const HnswPipnnParams& params, faiss::HNSW* hnsw) {
  for (int level = 1; level <= hnsw->max_level; level++) {
    std::vector<int32_t> ids;
    for (size_t i = 0; i < n; i++) {
      if (hnsw->levels[i] > level) ids.push_back(int32_t(i));
    }
    if (ids.size() < 2) continue;
    const LayerParams lp = LayerParamsFor(params, *hnsw, level, ids.size());
    std::unique_ptr<float[]> rows(new float[ids.size() * d]);
#pragma omp parallel for schedule(static) num_threads(lp.threads)
    for (int64_t i = 0; i < int64_t(ids.size()); i++) {
      memcpy(rows.get() + size_t(i) * d, x + size_t(ids[i]) * d, sizeof(float) * d);
    }
    LayerGraph layer;
    LayerStats stats;
    const LayerResult built = BuildLayer(kernels, rows.get(), ids.size(), d, lp, &layer, &stats);
    if (built != LayerResult::kBuilt) return built;
    PutLevel(layer, level, ids, lp.threads, hnsw);
  }
  return LayerResult::kBuilt;
}

// The rows a walk over level 0 from |start| does not reach, ascending.
std::vector<int32_t> UnreachedRows(const faiss::HNSW& hnsw, size_t n, int32_t start) {
  std::vector<uint8_t> seen(n, 0);
  std::vector<int32_t> todo{start};
  seen[start] = 1;
  size_t reached = 1;
  while (!todo.empty()) {
    const int32_t u = todo.back();
    todo.pop_back();
    size_t begin, end;
    hnsw.neighbor_range(u, 0, &begin, &end);
    for (size_t j = begin; j < end && hnsw.neighbors[j] >= 0; j++) {
      const int32_t v = hnsw.neighbors[j];
      if (!seen[v]) {
        seen[v] = 1;
        reached++;
        todo.push_back(v);
      }
    }
  }
  std::vector<int32_t> unreached;
  unreached.reserve(n - reached);
  for (size_t i = 0; i < n && unreached.size() < n - reached; i++) {
    if (!seen[i]) unreached.push_back(int32_t(i));
  }
  return unreached;
}

/// Where the reachability walk and the repair's searches start, and the rows that walk misses.
struct WalkStart {
  int32_t row;
  std::vector<int32_t> unreached;
};

// The walk starts at the entry point: a search can't return a row that no walk from there reaches.
// An entry point inside a small group of rows cut off from the rest misses nearly every row of a
// sound graph, though: searches leave such a group through the upper levels. Then the next rows by
// level are tried, and the first whose walk reaches the bulk is the start; the small group is what
// the repair links. A start on the top level becomes the entry point as well.
WalkStart ChooseWalkStart(size_t n, faiss::HNSW* hnsw) {
  const size_t most = n / kMaxUnreachedShare;
  WalkStart start{hnsw->entry_point, UnreachedRows(*hnsw, n, hnsw->entry_point)};
  if (start.unreached.size() <= most) return start;

  // The highest rows after the entry point, lowest id first among equals.
  std::vector<int32_t> others;
  for (size_t i = 0; i < n; i++) {
    if (int32_t(i) == hnsw->entry_point) continue;
    auto at = others.end();
    while (at != others.begin() && hnsw->levels[*(at - 1)] < hnsw->levels[i]) --at;
    if (size_t(at - others.begin()) < kOtherWalkStarts) {
      others.insert(at, int32_t(i));
      if (others.size() > kOtherWalkStarts) others.pop_back();
    }
  }
  for (int32_t row : others) {
    std::vector<int32_t> unreached = UnreachedRows(*hnsw, n, row);
    if (unreached.size() > most) continue;
    if (hnsw->levels[row] - 1 == hnsw->max_level) hnsw->entry_point = row;
    return WalkStart{row, std::move(unreached)};
  }
  return start;
}

// HNSW's insertion step appends a link into a free slot without looking at the links the row has. A
// repaired row has links already, so it or a row it links back can come out listing a neighbor
// twice. Keeps the first of each.
void RemoveRepeatedLinks(size_t n, int threads, faiss::HNSW* hnsw) {
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t i = 0; i < int64_t(n); i++) {
    size_t begin, end;
    hnsw->neighbor_range(i, 0, &begin, &end);
    faiss::HNSW::storage_idx_t* links = &hnsw->neighbors[begin];
    const size_t R = end - begin;
    size_t kept = 0;
    for (size_t j = 0; j < R && links[j] >= 0; j++) {
      if (std::find(links, links + kept, links[j]) == links + kept) links[kept++] = links[j];
    }
    std::fill(links + kept, links + R, -1);
  }
}

// Links every unreached row the way HNSW inserts one: a level-0 search for its neighbors from the
// walk's start, which only sees reached rows, then links both ways. The search compares the float
// rows by L2 or inner product, as an insertion does.
// `start.unreached` are the rows the first walk missed; a repaired row can be the way into others,
// so the walk and the repair repeat.
void RepairUnreached(const float* x, size_t n, size_t d, const HnswPipnnParams& params,
                     WalkStart start, faiss::HNSW* hnsw, HnswPipnnStats* stats) {
  std::vector<int32_t>& unreached = start.unreached;
  faiss::IndexFlat rows(
      static_cast<faiss::idx_t>(d),
      params.inner_product ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);  // a view of x
  rows.codes = faiss::MaybeOwnedVector<uint8_t>::create_view(const_cast<float*>(x),
                                                             n * d * sizeof(float), nullptr);
  rows.ntotal = static_cast<faiss::idx_t>(n);
  std::unique_ptr<faiss::DistanceComputer> dis;
  std::unique_ptr<faiss::LockVector> locks;
  std::unique_ptr<faiss::VisitedTable> visited;
  // A cosine index can be searched by inner product; its unit rows are compared by L2 here.
  const bool similarity = hnsw->is_similarity;
  hnsw->is_similarity = params.inner_product;
  const faiss::HNSW::storage_idx_t entry = start.row;
  for (int round = 0; round < kRepairRounds; round++) {
    if (round > 0) unreached = UnreachedRows(*hnsw, n, entry);
    if (unreached.empty()) break;
    if (dis == nullptr) {
      dis.reset(rows.get_distance_computer());
      locks = std::make_unique<faiss::LockVector>(n);
      visited = faiss::VisitedTable::create(n, hnsw->use_visited_hashset);
    }
    for (int32_t row : unreached) {
      dis->set_query(x + size_t(row) * d);
      // An insertion's search can't meet the row it inserts. This row has links already and may
      // have become reachable through a row repaired before it: marked visited, the search passes
      // it by instead of linking it to itself.
      visited->set(size_t(row));
      // add_links_starting_from expects the row's own lock held; rows are few, so they go one at a
      // time.
      locks->lock(size_t(row));
      try {
        hnsw->add_links_starting_from(*dis, row, entry, (*dis)(entry), 0, *locks, *visited);
      } catch (...) {
        locks->unlock(size_t(row));
        throw;
      }
      locks->unlock(size_t(row));
    }
    stats->repaired_rows += unreached.size();
  }
  hnsw->is_similarity = similarity;
  // The last round's repairs are not walked again above.
  if (!unreached.empty()) stats->unreached_after_repair = UnreachedRows(*hnsw, n, entry).size();
  if (stats->repaired_rows > 0) RemoveRepeatedLinks(n, params.threads, hnsw);
}

}  // namespace

HnswPipnnResult BuildHnswGraph(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                               const HnswPipnnParams& params, faiss::HNSW* graph,
                               HnswPipnnStats* stats) {
  T_CHECK_EQ(graph->levels.size(), 0u) << "the PiPNN build needs an empty graph";
  T_CHECK(n > 0 && n <= size_t(std::numeric_limits<int32_t>::max()) && d > 0 && d <= kMaxDim);
  T_CHECK(params.fanout >= 3 && params.fanout <= kMaxFanout && params.fanout % 3 == 0);
  T_CHECK(params.candidates >= 1 && params.candidates <= kMaxCandidates);

  LayerGraph level0;
  const LayerResult built =
      BuildLayer(kernels, x, n, d, LayerParamsFor(params, *graph, 0, n), &level0, &stats->level0);
  if (built == LayerResult::kCoarseCodes) return HnswPipnnResult::kCoarseCodes;
  if (built == LayerResult::kUnevenLengths) return HnswPipnnResult::kUnevenLengths;
  // Every row the same: no row links another.
  if (built != LayerResult::kBuilt || stats->level0.copies + 1 >= n) {
    return HnswPipnnResult::kUnencodableRows;
  }
  AssignLevels(n, graph);
  PutLevel(level0, 0, {}, params.threads, graph);
  level0 = LayerGraph();

  // A sound batch graph leaves a few rows out of reach, for the repair. A graph that leaves many
  // is not worth repairing one row at a time.
  double t0 = Seconds();
  WalkStart start = ChooseWalkStart(n, graph);
  stats->unreached_rows = start.unreached.size();
  stats->repair_s = Seconds() - t0;
  if (start.unreached.size() > n / kMaxUnreachedShare) return HnswPipnnResult::kTooManyUnreached;

  t0 = Seconds();
  if (BuildUpperLevels(kernels, x, n, d, params, graph) != LayerResult::kBuilt) {
    return HnswPipnnResult::kUnencodableRows;
  }
  stats->upper_levels_s = Seconds() - t0;

  t0 = Seconds();
  RepairUnreached(x, n, d, params, std::move(start), graph, stats);
  stats->repair_s += Seconds() - t0;
  return HnswPipnnResult::kBuilt;
}

}  // namespace pipnn
}  // namespace tenann
