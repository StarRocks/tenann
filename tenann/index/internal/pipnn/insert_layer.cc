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

#include "tenann/index/internal/pipnn/insert_layer.h"

#include <omp.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <queue>
#include <utility>
#include <vector>

#include "faiss/impl/VisitedTable.h"
#include "tenann/index/internal/pipnn/omp_guard.h"

namespace tenann {
namespace pipnn {

namespace {

/// A batch is at most this share of the rows inserted before it: rows of one batch do not see each
/// other.
constexpr size_t kBatchShare = 8;

using Found = std::pair<int32_t, int32_t>;  // (distance, row): ties go to the lower row

/// What a thread keeps between searches.
struct SearchScratch {
  explicit SearchScratch(size_t n) : visited(faiss::VisitedTable::create(n)) {}

  Scratch kernel;
  std::unique_ptr<faiss::VisitedTable> visited;
  std::vector<int32_t> ids, dist, picked;
  std::priority_queue<Found, std::vector<Found>, std::greater<Found>> todo;
  std::priority_queue<Found> best;
};
using Scratches = std::vector<std::unique_ptr<SearchScratch>>;

SearchScratch* OwnScratch(size_t n, Scratches* scratch) {
  std::unique_ptr<SearchScratch>& sc = (*scratch)[omp_get_thread_num()];
  if (sc == nullptr) sc = std::make_unique<SearchScratch>(n);
  return sc.get();
}

// HNSW's search of one level: the `ef` nearest rows to `row` it meets from `entry` on, without the
// row itself, into sc->ids.
void SearchLayer(const Int8Kernels& kernels, const Rows8& rows, const LinkLists& g, int32_t row,
                 int32_t entry, size_t ef, SearchScratch* sc) {
  sc->visited->advance();
  sc->todo = {};
  sc->best = {};
  auto offer = [&](int32_t dist, int32_t id) {
    const Found f{dist, id};
    if (sc->best.size() >= ef && !(f < sc->best.top())) return;
    sc->todo.push(f);
    sc->best.push(f);
    if (sc->best.size() > ef) sc->best.pop();
  };
  sc->visited->set(size_t(row));
  sc->visited->set(size_t(entry));
  sc->dist.resize(size_t(g.degree));
  kernels.distances(rows, row, &entry, 1, &sc->kernel, sc->dist.data());
  offer(sc->dist[0], entry);
  while (!sc->todo.empty()) {
    const Found at = sc->todo.top();
    if (sc->best.size() >= ef && sc->best.top() < at) break;
    sc->todo.pop();
    const int32_t* links = g.of(size_t(at.second));
    sc->ids.clear();
    for (int j = 0; j < g.degree && links[j] >= 0; j++) {
      if (sc->visited->set(size_t(links[j]))) sc->ids.push_back(links[j]);
    }
    kernels.distances(rows, row, sc->ids.data(), sc->ids.size(), &sc->kernel, sc->dist.data());
    for (size_t j = 0; j < sc->ids.size(); j++) offer(sc->dist[j], sc->ids[j]);
  }
  sc->ids.clear();
  for (; !sc->best.empty(); sc->best.pop()) sc->ids.push_back(sc->best.top().second);
}

size_t Length(const int32_t* list, size_t degree) {
  size_t len = 0;
  while (len < degree && list[len] >= 0) len++;
  return len;
}

// Links |ids| to the rows they find from |entry|, and those back to them. A full list is chosen
// anew from old and new links together if |reselect|, and else left as it is: the selection rule
// keeps few of the links that others added, and one it drops can be the only one to its row.
// Returns the rows each of |ids| links, |graph.degree| per row, nearest first and -1 padded.
std::vector<int32_t> LinkBatch(const Int8Kernels& kernels, const Rows8& rows, const int32_t* ids,
                               size_t count, int32_t entry, size_t ef, int threads,
                               const LinkLists& graph, bool reselect, Scratches* scratch) {
  const size_t n = rows.n, R = size_t(graph.degree);
  std::vector<int32_t> found(count * R);  // the rows each of the batch will link, -1 padded
  OmpGuard guard;
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads) if (count > 1)
  for (int64_t i = 0; i < int64_t(count); i++) {
    guard.Run([&] {
      SearchScratch* sc = OwnScratch(n, scratch);
      SearchLayer(kernels, rows, graph, ids[i], entry, ef, sc);
      kernels.prune(rows, ids[i], sc->ids.data(), sc->ids.size(), graph.degree, &sc->kernel,
                    found.data() + size_t(i) * R);
    });
  }
  guard.Rethrow();

  std::vector<std::pair<int32_t, int32_t>> back;  // (linked row, row of the batch)
  for (size_t i = 0; i < count; i++) {
    const int32_t* picked = found.data() + i * R;
    int32_t* own = graph.of(size_t(ids[i]));
    const size_t had = Length(own, R);
    size_t len = had;
    for (size_t j = 0; j < R && picked[j] >= 0; j++) {
      back.emplace_back(picked[j], ids[i]);
      if (len < R && std::find(own, own + had, picked[j]) == own + had) own[len++] = picked[j];
    }
  }

  // Every row the batch links gets the batch's rows that link it.
  std::sort(back.begin(), back.end());
  std::vector<size_t> groups;
  for (size_t t = 0; t < back.size(); t++) {
    if (t == 0 || back[t].first != back[t - 1].first) groups.push_back(t);
  }
  groups.push_back(back.size());
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads) if (groups.size() > 17)
  for (int64_t g = 0; g < int64_t(groups.size()) - 1; g++) {
    guard.Run([&] {
      SearchScratch* sc = OwnScratch(n, scratch);
      const int32_t row = back[groups[g]].first;
      int32_t* to = graph.of(size_t(row));
      const size_t len = Length(to, R);
      sc->ids.assign(to, to + len);
      for (size_t t = groups[g]; t < groups[g + 1]; t++) {
        const int32_t added = back[t].second;
        if (std::find(to, to + len, added) == to + len) sc->ids.push_back(added);
      }
      if (sc->ids.size() <= R || !reselect) {
        std::copy(sc->ids.begin() + len, sc->ids.begin() + std::min(sc->ids.size(), R), to + len);
        return;
      }
      sc->picked.resize(R);
      kernels.prune(rows, row, sc->ids.data(), sc->ids.size(), graph.degree, &sc->kernel,
                    sc->picked.data());
      std::copy(sc->picked.begin(), sc->picked.end(), to);
    });
  }
  guard.Rethrow();
  return found;
}

// Where all lists a row would go into are full, nothing leads to it. It goes into the list of the
// nearest row with a free slot its search from |entry| meets. Many such rows are near the same few
// rows, which much of the graph links and searches go through: these keep the links they have. Only
// where no row has a free slot it takes the place of a link, to a row that more than kEnoughLinks
// rows within reach link, so that no row loses its last links for it.
void LinkBackLeftOut(const Int8Kernels& kernels, const Rows8& rows, const std::vector<int32_t>& ids,
                     const std::vector<int32_t>& unreached, const std::vector<int32_t>& found,
                     int32_t entry, size_t ef, int threads, const LinkLists& graph,
                     Scratches* scratch) {
  constexpr int32_t kEnoughLinks = 4;
  const size_t n = rows.n, R = size_t(graph.degree);
  const auto links = [&](int32_t v, int32_t row) {
    const int32_t* list = graph.of(size_t(v));
    return std::find(list, list + R, row) != list + R;
  };
  std::vector<int32_t> left_out;
  for (size_t i = 0; i < ids.size(); i++) {
    const int32_t* begin = &found[i * R];
    if (std::none_of(begin, begin + Length(begin, R),
                     [&](int32_t v) { return links(v, ids[i]); })) {
      left_out.push_back(ids[i]);
    }
  }
  if (left_out.empty()) return;

  // The rows each of them meets, nearest first and -1 padded.
  const size_t most = std::min(ef, 4 * R);
  std::vector<int32_t> met(left_out.size() * most, -1);
  OmpGuard guard;
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads) if (left_out.size() > 1)
  for (int64_t i = 0; i < int64_t(left_out.size()); i++) {
    guard.Run([&] {
      SearchScratch* sc = OwnScratch(n, scratch);
      SearchLayer(kernels, rows, graph, left_out[i], entry, ef, sc);  // the farthest first
      std::copy_n(sc->ids.rbegin(), std::min(most, sc->ids.size()), &met[size_t(i) * most]);
    });
  }
  guard.Rethrow();

  // A row the batch has linked can link one that is left out, which is then within reach.
  std::vector<size_t> no_slot;
  for (size_t i = 0; i < left_out.size(); i++) {
    const int32_t* near = &met[i * most];
    const int32_t* end = near + Length(near, most);
    const int32_t* to = std::find_if(near, end, [&](int32_t v) {
      return Length(graph.of(size_t(v)), R) < R || links(v, left_out[i]);
    });
    if (to == end) {
      no_slot.push_back(i);
    } else if (!links(*to, left_out[i])) {
      int32_t* list = graph.of(size_t(*to));
      list[Length(list, R)] = left_out[i];
    }
  }
  if (no_slot.empty()) return;

  std::vector<uint8_t> out_of_reach(n, 0);
  for (int32_t i : unreached) out_of_reach[i] = 1;
  std::vector<int32_t> links_to(n, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t i = 0; i < int64_t(n); i++) {
    if (out_of_reach[i]) continue;
    const int32_t* list = graph.of(size_t(i));
    for (size_t j = 0; j < R && list[j] >= 0; j++) {
      __atomic_fetch_add(&links_to[list[j]], 1, __ATOMIC_RELAXED);
    }
  }
  for (size_t i : no_slot) {
    const int32_t* near = &met[i * most];
    for (size_t t = 0; t < Length(near, most); t++) {
      int32_t* list = graph.of(size_t(near[t]));
      size_t slot = R;
      while (slot > 0 && links_to[list[slot - 1]] <= kEnoughLinks) slot--;
      if (slot == 0) continue;
      links_to[list[slot - 1]]--;
      list[slot - 1] = left_out[i];
      links_to[left_out[i]]++;
      break;
    }
  }
}

}  // namespace

void InsertLayer(const Int8Kernels& kernels, const Rows8& rows, const std::vector<int32_t>& order,
                 const InsertParams& params, LayerGraph* out) {
  const size_t n = rows.n, R = size_t(params.degree);
  out->n = n;
  out->degree = params.degree;
  out->next_copy.clear();
  out->links.reset(new int32_t[n * R]);
  std::fill_n(out->links.get(), n * R, -1);
  const LinkLists graph{out->links.get(), nullptr, params.degree};
  Scratches scratch(params.threads);
  for (size_t begin = 1; begin < n;) {
    const size_t count = std::min(n - begin, std::max<size_t>(1, begin / kBatchShare));
    LinkBatch(kernels, rows, order.data() + begin, count, order[0], size_t(params.ef),
              params.threads, graph, /*reselect=*/true, &scratch);
    begin += count;
  }
}

void LinkRows(const Int8Kernels& kernels, const Rows8& rows, const std::vector<int32_t>& ids,
              const std::vector<int32_t>& unreached, int32_t entry, int ef, int threads,
              const LinkLists& graph) {
  Scratches scratch(threads);
  const std::vector<int32_t> found =
      LinkBatch(kernels, rows, ids.data(), ids.size(), entry, size_t(ef), threads, graph,
                /*reselect=*/false, &scratch);
  LinkBackLeftOut(kernels, rows, ids, unreached, found, entry, size_t(ef), threads, graph,
                  &scratch);
}

}  // namespace pipnn
}  // namespace tenann
