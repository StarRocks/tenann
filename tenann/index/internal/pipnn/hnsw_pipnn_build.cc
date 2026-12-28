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
#include "faiss/impl/ResultHandler.h"
#include "faiss/impl/VisitedTable.h"
#include "faiss/impl/hnsw/LockVector.h"
#include "faiss/utils/random.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/pipnn/insert_layer.h"
#include "tenann/index/internal/pipnn/omp_guard.h"

namespace tenann {
namespace pipnn {

namespace {

/// Level 0 builds with this seed, and the rows of level l are inserted in an order drawn from
/// kSeed + l.
constexpr int64_t kSeed = 1234;
/// A repaired row can be the way into others, so the walk and the repair repeat, at most this
/// often.
constexpr int kRepairRounds = 4;
/// The length of the result list when the finished graph is searched for some of its rows.
constexpr int kFoundEf = 128;
/// Upper levels are small: a thread per this many rows, so that idle ones don't spin.
constexpr size_t kRowsPerThread = 4096;
/// When the walk from the entry point misses too many rows, the walks from this many other rows
/// are tried. A row drawn from a sound graph is in its bulk 31 times in 32.
constexpr size_t kOtherWalkStarts = 3;
/// Where few rows are near neighbors of others, the same build of a sample leaves many out of reach
/// too, and shows it before the time for all rows is spent. One row in kRowsPerSampled is drawn, if
/// that makes kMinSampledRows, and the batch build is given up when more than one of them in
/// kMaxUnreachedSampled is out of reach. That is far over the share allowed for all rows
/// (kMaxUnreachedShare): below it the sample can't tell, and the whole build decides. On 12
/// datasets the sample missed 21% to 43% of its rows where the whole build failed, and at most 5.4%
/// where it did not.
constexpr size_t kRowsPerSampled = 16;
constexpr size_t kMinSampledRows = 6144;
/// What a sample shows depends on the data, not on how many rows it was drawn from: more than this
/// many rows cost time and tell no more.
constexpr size_t kMaxSampledRows = 65536;
constexpr size_t kMaxUnreachedSampled = 8;
/// The sample comes on top of the build, so it takes the threads it can use.
constexpr size_t kSampledRowsPerThread = 512;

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

// Links the rows that most others link, one in kHubShare, to one another on level 0, by insertion
// into a layer of their own. Where rows form groups, a search that starts in the wrong one ends at
// the rows of that group nearest to it, which are such rows, more so where lengths differ and short
// rows are near to everything. Its way out has to start there; links of near rows only lead back
// into the group. Such rows have full lists: a link gives way if it is in the second half, where
// the links are that others chose, and many rows link the same row.
void AddHubLinks(const Int8Kernels& kernels, const Rows8& codes,
                 const std::vector<uint8_t>& is_copy, int threads, faiss::HNSW* hnsw) {
  constexpr size_t kHubShare = 64;
  constexpr int32_t kEnoughLinks = 4;
  const size_t n = codes.n, R = size_t(hnsw->nb_neighbors(0));
  auto links_of = [&](size_t i) { return &hnsw->neighbors[hnsw->offsets[i]]; };
  std::vector<int32_t> linked(n, 0);  // how many rows link the row
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t i = 0; i < int64_t(n); i++) {
    const int32_t* links = links_of(size_t(i));
    for (size_t j = 0; j < R && links[j] >= 0; j++) {
      __atomic_fetch_add(&linked[links[j]], 1, __ATOMIC_RELAXED);
    }
  }
  std::vector<int32_t> hubs;
  for (size_t i = 0; i < n; i++) {
    if (!is_copy[i]) hubs.push_back(int32_t(i));
  }
  const size_t count = std::min(hubs.size(), n / kHubShare);
  if (count < 2) return;
  std::nth_element(hubs.begin(), hubs.begin() + count - 1, hubs.end(), [&](int32_t a, int32_t b) {
    return linked[a] > linked[b] || (linked[a] == linked[b] && a < b);
  });
  hubs.resize(count);
  std::sort(hubs.begin(), hubs.end());

  InsertParams lp;
  lp.degree = int(std::max<size_t>(R / 2, 1));
  lp.ef = std::max(hnsw->efConstruction, 1);
  lp.threads = std::min<int>(threads, int(1 + count / kRowsPerThread));
  LayerGraph layer;
  InsertLayer(kernels, SelectRows(codes, hubs, lp.threads), InsertionOrder(hubs, kSeed, *hnsw), lp,
              &layer);
  for (size_t i = 0; i < count; i++) {
    int32_t* links = links_of(size_t(hubs[i]));
    size_t len = size_t(std::find(links, links + R, -1) - links);
    size_t slot = R;  // the slots from here on have given way or can't
    for (int j = 0; j < layer.degree; j++) {
      const int32_t at = layer.links[i * layer.degree + j];
      if (at < 0) break;
      const int32_t hub = hubs[at];
      if (std::find(links, links + len, hub) != links + len) continue;
      if (len < R) {
        links[len++] = hub;
      } else {
        do {
          slot--;
        } while (slot >= R / 2 && (is_copy[links[slot]] || linked[links[slot]] <= kEnoughLinks));
        if (slot < R / 2) break;
        linked[links[slot]]--;
        links[slot] = hub;
      }
      linked[hub]++;
    }
  }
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

// How many of these rows any row links on level 0.
size_t LinkedRows(const faiss::HNSW& hnsw, const std::vector<int32_t>& rows) {
  std::vector<uint8_t> linked(hnsw.levels.size(), 0);
  const size_t R = size_t(hnsw.nb_neighbors(0));
  for (size_t i = 0; i < hnsw.levels.size(); i++) {
    const int32_t* links = &hnsw.neighbors[hnsw.offsets[i]];
    for (size_t j = 0; j < R && links[j] >= 0; j++) linked[links[j]] = 1;
  }
  return size_t(std::count_if(rows.begin(), rows.end(), [&](int32_t r) { return linked[r]; }));
}

// The walk starts at the entry point: a search can't return a row that no walk from there reaches.
// An entry point inside a small group of rows cut off from the rest misses nearly every row of a
// sound graph, though: searches leave such a group through the upper levels. Then the next rows by
// level are tried, and the first whose walk reaches the bulk is the start; the small group is what
// the repair links. A start on the top level becomes the entry point as well.
WalkStart ChooseWalkStart(size_t n, const std::vector<uint8_t>& is_copy, faiss::HNSW* hnsw) {
  const size_t most = n / kMaxUnreachedAloneShare;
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

bool IsZero(const float* row, size_t d) {
  return std::all_of(row, row + d, [](float v) { return v == 0; });
}

bool HasZeroRow(const float* x, size_t n, size_t d, int threads) {
  int zero = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(| : zero)
  for (int64_t i = 0; i < int64_t(n); i++) zero |= IsZero(x + size_t(i) * d, d);
  return zero != 0;
}

// Keeps the best distance of a search, or the largest product.
struct BestResult : faiss::ResultHandler {
  explicit BestResult(bool similarity) {
    const float worst = std::numeric_limits<float>::infinity();
    threshold = similarity ? -worst : worst;
  }
  bool add_result(float distance, int64_t) override {
    threshold = distance;
    return true;
  }
};

// Searches the finished graph for some of its rows, as the index will be searched, and
// returns the share that is found: the row or one as near. A walk that reaches every row says
// little about searches, which only ever follow the nearest rows they have seen.
double FoundShare(const float* x, size_t n, size_t d, const std::vector<uint8_t>& is_copy,
                  int threads, const faiss::HNSW& hnsw) {
  // A share of the rows, so that the searches take about 1% of the build at any size.
  constexpr size_t kRowsPerSearch = 1000, kMinSample = 100, kMaxSample = 500;
  const size_t sample = std::min(n, std::clamp(n / kRowsPerSearch, kMinSample, kMaxSample));
  faiss::IndexFlat rows(
      static_cast<faiss::idx_t>(d),
      hnsw.is_similarity ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);  // a view of x
  rows.codes = faiss::MaybeOwnedVector<uint8_t>::create_view(const_cast<float*>(x),
                                                             n * d * sizeof(float), nullptr);
  rows.ntotal = static_cast<faiss::idx_t>(n);
  faiss::SearchParametersHNSW params;
  params.efSearch = kFoundEf;
  size_t tried = 0, found = 0;
  OmpGuard guard;
#pragma omp parallel for schedule(dynamic, 8) num_threads(threads) reduction(+ : tried, found)
  for (int64_t s = 0; s < int64_t(sample); s++) {
    guard.Run([&] {
      // The first row of its stretch that stands for itself. A zero row is no answer by product.
      size_t row = size_t(s) * n / sample;
      const size_t end = (size_t(s) + 1) * n / sample;
      while (row < end && (is_copy[row] || (hnsw.is_similarity && IsZero(x + row * d, d)))) row++;
      if (row == end) return;
      const std::unique_ptr<faiss::DistanceComputer> dis(rows.get_distance_computer());
      dis->set_query(x + row * d);
      const std::unique_ptr<faiss::VisitedTable> visited =
          faiss::VisitedTable::create(n, hnsw.use_visited_hashset);
      BestResult best(hnsw.is_similarity);
      hnsw.search(*dis, nullptr, best, *visited, &params);
      const float itself = (*dis)(static_cast<faiss::idx_t>(row));
      tried++;
      found += hnsw.is_similarity ? best.threshold >= itself : best.threshold <= itself;
    });
  }
  guard.Rethrow();
  return tried == 0 ? 1 : double(found) / tried;
}

// Builds level 0 of all rows, with what the copies and the hub rows add, and walks it.
HnswPipnnResult BuildLevel0(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                            const HnswPipnnParams& params, faiss::HNSW* graph, Rows8* codes,
                            std::vector<uint8_t>* is_copy, WalkStart* start,
                            HnswPipnnStats* stats) {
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
  const LayerResult built = BuildLayer(kernels, x, n, d, lp, &level0, &stats->level0, codes);
  if (built == LayerResult::kCoarseCodes) return HnswPipnnResult::kCoarseCodes;
  if (built == LayerResult::kUnevenLengths) return HnswPipnnResult::kUnevenLengths;
  // Every row the same: no row links another.
  if (built != LayerResult::kBuilt || stats->level0.copies + 1 >= n) {
    return HnswPipnnResult::kUnencodableRows;
  }
  is_copy->assign(n, 0);
  for (int32_t c : level0.next_copy) {
    if (c < 0) continue;
    (*is_copy)[c] = 1;
    levels[c] = 1;
  }
  SetLevels(std::move(levels), graph);
  PutLevel(level0, 0, {}, params.threads, graph);
  LinkCopies(level0, *is_copy, graph);
  level0 = LayerGraph();
  AddHubLinks(kernels, *codes, *is_copy, params.threads, graph);

  const double t0 = Seconds();
  *start = ChooseWalkStart(n, *is_copy, graph);
  stats->unreached_rows = start->unreached.size();
  stats->repair_s = Seconds() - t0;
  return HnswPipnnResult::kBuilt;
}

// The share of a sample of the rows that is out of reach when only the sample is built, one row
// drawn from each of `count` equal ranges. 0 where the sample can't be built.
double UnreachedShareOfSample(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                              size_t count, const HnswPipnnParams& params,
                              const faiss::HNSW& graph) {
  std::vector<float> rows(count * d);
  faiss::RandomGenerator rng(kSeed);
  for (size_t i = 0; i < count; i++) {
    const size_t first = n * i / count, end = n * (i + 1) / count;
    const float* row = x + (first + size_t(rng.rand_int64()) % (end - first)) * d;
    std::copy(row, row + d, rows.data() + i * d);
  }
  HnswPipnnParams p = params;
  p.threads = std::min<int>(params.threads, int(1 + count / kSampledRowsPerThread));
  faiss::HNSW sample = graph;
  Rows8 codes;
  std::vector<uint8_t> is_copy;
  WalkStart start;
  HnswPipnnStats stats;
  const HnswPipnnResult built =
      BuildLevel0(kernels, rows.data(), count, d, p, &sample, &codes, &is_copy, &start, &stats);
  return built == HnswPipnnResult::kBuilt ? double(stats.unreached_rows) / count : 0;
}

}  // namespace

HnswPipnnResult BuildHnswGraph(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                               const HnswPipnnParams& requested, faiss::HNSW* graph,
                               HnswPipnnStats* stats) {
  HnswPipnnParams params = requested;
  T_CHECK_EQ(graph->levels.size(), 0u) << "the PiPNN build needs an empty graph";
  T_CHECK(n > 0 && n <= size_t(std::numeric_limits<int32_t>::max()) && d > 0 && d <= kMaxDim);
  T_CHECK(params.fanout >= 3 && params.fanout <= kMaxFanout && params.fanout % 3 == 0);
  T_CHECK(params.candidates >= 1 && params.candidates <= kMaxCandidates);

  // Unit rows are in the same order by L2 as by inner product, but not a zero row among them: by L2
  // it is nearer to a row than all rows more than 60 degrees away, often nearer than any other. An
  // index searched by inner product then got a graph where every row links the zero row and little
  // else.
  if (graph->is_similarity && !params.inner_product) {
    params.inner_product = HasZeroRow(x, n, d, params.threads);
  }

  if (const size_t count = std::min(n / kRowsPerSampled, kMaxSampledRows);
      count >= kMinSampledRows) {
    const double t0 = Seconds();
    stats->sample_unreached = UnreachedShareOfSample(kernels, x, n, d, count, params, *graph);
    stats->sample_s = Seconds() - t0;
    stats->sampled_rows = count;
    if (stats->sample_unreached > 1.0 / kMaxUnreachedSampled) {
      return HnswPipnnResult::kTooManyUnreached;
    }
  }

  Rows8 codes;
  std::vector<uint8_t> is_copy;
  WalkStart start;
  const HnswPipnnResult level0 =
      BuildLevel0(kernels, x, n, d, params, graph, &codes, &is_copy, &start, stats);
  if (level0 != HnswPipnnResult::kBuilt) return level0;

  // A sound batch graph leaves a few rows out of reach, for the repair. A graph that leaves many
  // is not worth repairing one row at a time.
  if (start.unreached.size() > n / kMaxUnreachedShare &&
      (start.unreached.size() > n / kMaxUnreachedAloneShare ||
       LinkedRows(*graph, start.unreached) > n / kMaxUnreachedShare)) {
    return HnswPipnnResult::kTooManyUnreached;
  }

  double t0 = Seconds();
  BuildUpperLevels(kernels, codes, params.threads, graph);
  codes = Rows8();
  stats->upper_levels_s = Seconds() - t0;

  t0 = Seconds();
  RepairUnreached(x, n, d, params, is_copy, std::move(start), graph, stats);
  if (stats->unreached_after_repair > n / kMaxUnreachedShare) {
    return HnswPipnnResult::kTooManyUnreached;
  }
  stats->found_share = FoundShare(x, n, d, is_copy, params.threads, *graph);
  stats->repair_s += Seconds() - t0;
  return stats->found_share < params.min_found_share ? HnswPipnnResult::kRowsNotFound
                                                     : HnswPipnnResult::kBuilt;
}

}  // namespace pipnn
}  // namespace tenann
