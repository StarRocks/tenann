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
#include "faiss/utils/random.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/pipnn/insert_layer.h"

namespace tenann {
namespace pipnn {

namespace {

/// Level 0 builds with this seed, and the rows of level l are inserted in an order drawn from
/// kSeed + l.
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

// Sets up an empty graph on these levels (above 0): every link empty, and the first row of the top
// level as the entry point.
void SetLevels(std::vector<int> levels, faiss::HNSW* hnsw) {
  hnsw->levels = std::move(levels);
  hnsw->max_level = hnsw->prepare_level_tab(hnsw->levels.size(), /*preset_levels=*/true);
  hnsw->entry_point = static_cast<faiss::HNSW::storage_idx_t>(
      std::max_element(hnsw->levels.begin(), hnsw->levels.end()) - hnsw->levels.begin());
}

// Writes a layer's links into one level of the HNSW; `ids` are the index rows of the layer's rows
// (all rows if empty).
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
}

// Level 0: hangs the copies of a row behind it in a tree. The row links the first copy, in a free
// slot or else in its last one, and every copy links the row's nearest neighbors in a quarter of
// its slots and the next copies in the others. A search that takes in the row can reach all its
// copies, hundreds of them in a few steps: with the row itself deleted, or a filter that only the
// last copy passes, that copy is still found.
void LinkCopies(const LayerGraph& g, faiss::HNSW* hnsw) {
  const size_t R = size_t(g.degree);
  auto row = [&](size_t i) {
    size_t begin, end;
    hnsw->neighbor_range(i, 0, &begin, &end);
    return &hnsw->neighbors[begin];
  };
  std::vector<int32_t> copies;
  for (size_t i = 0; i < g.next_copy.size(); i++) {
    if (g.links[i * R] < 0 || g.next_copy[i] < 0) continue;  // a copy, or a row without any
    copies.clear();
    for (int32_t c = g.next_copy[i]; c >= 0; c = g.next_copy[c]) copies.push_back(c);
    faiss::HNSW::storage_idx_t* first = row(i);
    const size_t degree = size_t(std::find(first, first + R, -1) - first);
    const size_t shared = std::min(degree, (R + 3) / 4);
    size_t next = 1;  // the next copy to link
    for (size_t k = 0; k < copies.size(); k++) {
      faiss::HNSW::storage_idx_t* to = row(size_t(copies[k]));
      std::copy(first, first + shared, to);
      size_t len = shared;
      while (len < R && next < copies.size()) to[len++] = copies[next++];
      // No more copies to link: the rest of the row's links.
      for (size_t j = shared; len < R && j < degree; j++) to[len++] = first[j];
    }
    first[std::min(degree, R - 1)] = copies[0];
  }
}

// Rows of level 1 link their neighbors there on level 0 too, in slots still free. The candidates of
// a block are all near one another, and where the rows form tight groups the links chosen from them
// lead to rows of the same group only. Insertion leaves long links with the rows it began with.
void AddLongLinks(const LayerGraph& level1, const std::vector<int32_t>& ids, faiss::HNSW* hnsw) {
  for (size_t i = 0; i < ids.size(); i++) {
    size_t begin, end;
    hnsw->neighbor_range(ids[i], 0, &begin, &end);
    auto links = hnsw->neighbors.begin() + begin;
    const size_t R = end - begin;
    size_t len = size_t(std::find(links, links + R, -1) - links);
    const size_t had = len;
    for (int j = 0; j < level1.degree && len < R; j++) {
      const int32_t v = level1.links[i * level1.degree + j];
      if (v < 0) break;
      if (std::find(links, links + had, ids[v]) == links + had) links[len++] = ids[v];
    }
  }
}

// Every level above 0 is a layer of its own over the rows on it, built by insertion: there are few
// of them.
LayerResult BuildUpperLevels(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                             const HnswPipnnParams& params, faiss::HNSW* hnsw) {
  for (int level = 1; level <= hnsw->max_level; level++) {
    std::vector<int32_t> ids;
    for (size_t i = 0; i < n; i++) {
      if (hnsw->levels[i] > level) ids.push_back(int32_t(i));
    }
    if (ids.size() < 2) continue;
    // As insertion does: rows of a higher level first, those of one level in random order. The
    // entry point comes first of all.
    std::vector<int> shuffled(ids.size());
    faiss::rand_perm(shuffled.data(), shuffled.size(), kSeed + level);
    std::vector<int32_t> order(shuffled.begin(), shuffled.end());
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
      const bool ea = ids[a] == hnsw->entry_point, eb = ids[b] == hnsw->entry_point;
      return ea != eb ? ea : hnsw->levels[ids[a]] > hnsw->levels[ids[b]];
    });
    InsertParams lp;
    lp.degree = hnsw->nb_neighbors(level);
    lp.ef = std::max(hnsw->efConstruction, 1);
    lp.inner_product = params.inner_product;
    lp.threads = std::min<int>(params.threads, int(1 + ids.size() / kRowsPerThread));
    std::unique_ptr<float[]> rows(new float[ids.size() * d]);
#pragma omp parallel for schedule(static) num_threads(lp.threads)
    for (int64_t i = 0; i < int64_t(ids.size()); i++) {
      memcpy(rows.get() + size_t(i) * d, x + size_t(ids[i]) * d, sizeof(float) * d);
    }
    LayerGraph layer;
    const LayerResult built = InsertLayer(kernels, rows.get(), ids.size(), d, order, lp, &layer);
    if (built != LayerResult::kBuilt) return built;
    PutLevel(layer, level, ids, lp.threads, hnsw);
    if (level == 1) AddLongLinks(layer, ids, hnsw);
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
WalkStart ChooseWalkStart(size_t n, const std::vector<uint8_t>& is_copy, faiss::HNSW* hnsw) {
  const size_t most = n / kMaxUnreachedShare;
  WalkStart start{hnsw->entry_point, UnreachedRows(*hnsw, n, hnsw->entry_point)};
  if (start.unreached.size() <= most) return start;

  // The highest rows after the entry point, lowest id first among equals.
  std::vector<int32_t> others;
  for (size_t i = 0; i < n; i++) {
    if (int32_t(i) == hnsw->entry_point || is_copy[i]) continue;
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

  // The levels insertion draws, except that copies are on level 0 only.
  std::vector<int> levels(n);
  for (int& level : levels) level = graph->random_level() + 1;

  LayerParams lp;
  lp.degree = graph->nb_neighbors(0);  // 2M
  lp.top_fanout = params.fanout / 3;
  lp.candidates = params.candidates;
  lp.inner_product = params.inner_product;
  lp.check_rows = true;
  lp.seed = kSeed;
  lp.threads = params.threads;
  lp.levels = &levels;
  LayerGraph level0;
  const LayerResult built = BuildLayer(kernels, x, n, d, lp, &level0, &stats->level0);
  if (built == LayerResult::kCoarseCodes) return HnswPipnnResult::kCoarseCodes;
  if (built == LayerResult::kUnevenLengths) return HnswPipnnResult::kUnevenLengths;
  // Every row the same: no row links another.
  if (built != LayerResult::kBuilt || stats->level0.copies + 1 >= n) {
    return HnswPipnnResult::kUnencodableRows;
  }
  std::vector<uint8_t> is_copy(n, 0);
  for (int32_t c : level0.next_copy) {
    if (c < 0) continue;
    is_copy[c] = 1;
    levels[c] = 1;
  }
  SetLevels(std::move(levels), graph);
  PutLevel(level0, 0, {}, params.threads, graph);
  LinkCopies(level0, graph);
  level0 = LayerGraph();

  // A sound batch graph leaves a few rows out of reach, for the repair. A graph that leaves many
  // is not worth repairing one row at a time.
  double t0 = Seconds();
  WalkStart start = ChooseWalkStart(n, is_copy, graph);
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
