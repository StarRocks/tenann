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

// Level 0: hangs the copies of a row behind it in a tree. The row links the root, in a free slot or
// else in its last one. A copy links the row, the copy after it, what the layer lists for it, and
// the next copies of the tree in all slots left, or else the row's nearest neighbors in a quarter
// of its slots. A search that takes in the row, or comes to one of its copies, can reach them all:
// with the row itself deleted, or a filter that only one copy passes, that copy is still found. It
// reads the lists of as many copies as its result list is long, so the few copies with others below
// them link as many as they can: two steps from the root are about (2M)^2 copies. The link to the
// copy after it is for later insertions, of the repair or of rows added to the index. A link to a
// full list drives out one of its farthest, and copies are all as far as one another: a copy, and
// all below it, would hang on a single link.
void LinkCopies(const LayerGraph& g, const std::vector<uint8_t>& is_copy, faiss::HNSW* hnsw) {
  const size_t R = size_t(g.degree);
  auto row = [&](size_t i) {
    size_t begin, end;
    hnsw->neighbor_range(i, 0, &begin, &end);
    return &hnsw->neighbors[begin];
  };
  std::vector<int32_t> copies;
  for (size_t i = 0; i < g.next_copy.size(); i++) {
    if (is_copy[i] || g.next_copy[i] < 0) continue;
    copies.clear();
    for (int32_t c = g.next_copy[i]; c >= 0; c = g.next_copy[c]) copies.push_back(c);
    // The layer lists rows with the first copies: these are the leaves.
    std::reverse(copies.begin(), copies.end());
    faiss::HNSW::storage_idx_t* first = row(i);
    const size_t degree = size_t(std::find(first, first + R, -1) - first);
    size_t next = 2;  // the next copy of the tree: the root has the one after it already
    for (size_t c = 0; c < copies.size(); c++) {
      faiss::HNSW::storage_idx_t* links = row(size_t(copies[c]));
      const int32_t* listed = g.links.get() + size_t(copies[c]) * R;
      size_t len = 0;
      links[len++] = int32_t(i);
      if (c + 1 < copies.size()) links[len++] = copies[c + 1];
      for (size_t k = 0; k < R / 4 && listed[k] >= 0 && len < R; k++) links[len++] = listed[k];
      if (next < copies.size()) {
        while (len < R && next < copies.size()) links[len++] = copies[next++];
      } else {
        const size_t taken = len;
        for (size_t k = 0; k < std::min(degree, R / 4) && len < R; k++) {
          if (std::find(links, links + taken, first[k]) == links + taken) links[len++] = first[k];
        }
      }
      std::fill(links + len, links + R, -1);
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

// The order of insertion into a layer over the rows `ids`: rows of a higher level first, those of
// one level in random order, as HNSW inserts them. The entry point comes first of all.
std::vector<int32_t> InsertionOrder(const std::vector<int32_t>& ids, int64_t seed,
                                    const faiss::HNSW& hnsw) {
  std::vector<int> shuffled(ids.size());
  faiss::rand_perm(shuffled.data(), shuffled.size(), seed);
  std::vector<int32_t> order(shuffled.begin(), shuffled.end());
  std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
    const bool ea = ids[a] == hnsw.entry_point, eb = ids[b] == hnsw.entry_point;
    return ea != eb ? ea : hnsw.levels[ids[a]] > hnsw.levels[ids[b]];
  });
  return order;
}

// Every level above 0 is a layer of its own over the rows on it, built by insertion: there are few
// of them. They keep the codes of level 0. A range of their own would be cut by the share of the
// rows that reach far, and the few rows of a level can have more of these than that share.
void BuildUpperLevels(const Int8Kernels& kernels, const Rows8& codes, int threads,
                      faiss::HNSW* hnsw) {
  for (int level = 1; level <= hnsw->max_level; level++) {
    std::vector<int32_t> ids;
    for (size_t i = 0; i < codes.n; i++) {
      if (hnsw->levels[i] > level) ids.push_back(int32_t(i));
    }
    if (ids.size() < 2) continue;
    InsertParams lp;
    lp.degree = hnsw->nb_neighbors(level);
    lp.ef = std::max(hnsw->efConstruction, 1);
    lp.threads = std::min<int>(threads, int(1 + ids.size() / kRowsPerThread));
    LayerGraph layer;
    InsertLayer(kernels, SelectRows(codes, ids, lp.threads),
                InsertionOrder(ids, kSeed + level, *hnsw), lp, &layer);
    PutLevel(layer, level, ids, lp.threads, hnsw);
    if (level == 1) AddLongLinks(layer, ids, hnsw);
  }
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

// The rows to repair among those a walk from `start` misses. Copies hang behind the row they are
// copies of and come back with it: they are left to a later walk while other rows are missing.
std::vector<int32_t> RowsToRepair(const faiss::HNSW& hnsw, size_t n, int32_t start,
                                  const std::vector<uint8_t>& is_copy) {
  std::vector<int32_t> unreached = UnreachedRows(hnsw, n, start);
  const auto copies = std::stable_partition(unreached.begin(), unreached.end(),
                                            [&](int32_t i) { return !is_copy[i]; });
  if (copies != unreached.begin()) unreached.erase(copies, unreached.end());
  return unreached;
}

// The walk starts at the entry point: a search can't return a row that no walk from there reaches.
// An entry point inside a small group of rows cut off from the rest misses nearly every row of a
// sound graph, though: searches leave such a group through the upper levels. Then the next rows by
// level are tried, and the first whose walk reaches the bulk is the start; the small group is what
// the repair links. A start on the top level becomes the entry point as well.
WalkStart ChooseWalkStart(size_t n, const std::vector<uint8_t>& is_copy, faiss::HNSW* hnsw) {
  const size_t most = n / kMaxUnreachedShare;
  WalkStart start{hnsw->entry_point, RowsToRepair(*hnsw, n, hnsw->entry_point, is_copy)};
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
    std::vector<int32_t> unreached = RowsToRepair(*hnsw, n, row, is_copy);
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
                     const std::vector<uint8_t>& is_copy, WalkStart start, faiss::HNSW* hnsw,
                     HnswPipnnStats* stats) {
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
    if (round > 0) unreached = RowsToRepair(*hnsw, n, entry, is_copy);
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
  Rows8 codes;
  const LayerResult built = BuildLayer(kernels, x, n, d, lp, &level0, &stats->level0, &codes);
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
  LinkCopies(level0, is_copy, graph);
  level0 = LayerGraph();

  // A sound batch graph leaves a few rows out of reach, for the repair. A graph that leaves many
  // is not worth repairing one row at a time.
  double t0 = Seconds();
  WalkStart start = ChooseWalkStart(n, is_copy, graph);
  stats->unreached_rows = start.unreached.size();
  stats->repair_s = Seconds() - t0;
  if (start.unreached.size() > n / kMaxUnreachedShare) return HnswPipnnResult::kTooManyUnreached;

  t0 = Seconds();
  BuildUpperLevels(kernels, codes, params.threads, graph);
  codes = Rows8();
  stats->upper_levels_s = Seconds() - t0;

  t0 = Seconds();
  RepairUnreached(x, n, d, params, is_copy, std::move(start), graph, stats);
  stats->repair_s += Seconds() - t0;
  return HnswPipnnResult::kBuilt;
}

}  // namespace pipnn
}  // namespace tenann
