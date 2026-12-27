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
  Scratch kernel;
  std::vector<uint32_t> visited;  // the last search that saw the row
  uint32_t search = 0;
  std::vector<int32_t> ids, dist;
  std::priority_queue<Found, std::vector<Found>, std::greater<Found>> todo;
  std::priority_queue<Found> best;
};

// HNSW's search of one level: the `ef` nearest rows to `row` it meets from `entry` on, into
// sc->ids.
void SearchLayer(const Int8Kernels& kernels, const Rows8& rows, const LayerGraph& g, int32_t row,
                 int32_t entry, size_t ef, SearchScratch* sc) {
  if (sc->visited.empty()) sc->visited.assign(g.n, 0);
  const uint32_t search = ++sc->search;
  sc->todo = {};
  sc->best = {};
  auto offer = [&](int32_t dist, int32_t id) {
    const Found f{dist, id};
    if (sc->best.size() >= ef && !(f < sc->best.top())) return;
    sc->todo.push(f);
    sc->best.push(f);
    if (sc->best.size() > ef) sc->best.pop();
  };
  sc->visited[entry] = search;
  sc->dist.resize(size_t(g.degree));
  kernels.distances(rows, row, &entry, 1, &sc->kernel, sc->dist.data());
  offer(sc->dist[0], entry);
  while (!sc->todo.empty()) {
    const Found at = sc->todo.top();
    if (sc->best.size() >= ef && sc->best.top() < at) break;
    sc->todo.pop();
    const int32_t* links = g.links.get() + size_t(at.second) * g.degree;
    sc->ids.clear();
    for (int j = 0; j < g.degree && links[j] >= 0; j++) {
      if (sc->visited[links[j]] == search) continue;
      sc->visited[links[j]] = search;
      sc->ids.push_back(links[j]);
    }
    kernels.distances(rows, row, sc->ids.data(), sc->ids.size(), &sc->kernel, sc->dist.data());
    for (size_t j = 0; j < sc->ids.size(); j++) offer(sc->dist[j], sc->ids[j]);
  }
  sc->ids.clear();
  for (; !sc->best.empty(); sc->best.pop()) sc->ids.push_back(sc->best.top().second);
}

}  // namespace

LayerResult InsertLayer(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                        const std::vector<int32_t>& order, const InsertParams& params,
                        LayerGraph* out) {
  const int threads = params.threads;
  const size_t R = size_t(params.degree);
  out->n = n;
  out->degree = params.degree;
  out->next_copy.clear();
  out->links.reset(new int32_t[n * R]);
  std::fill_n(out->links.get(), n * R, -1);
  int32_t* links = out->links.get();
  if (n < 2) return LayerResult::kBuilt;

  Rows8 rows;
  if (!EncodeRows(kernels, x, n, d, {}, threads, &rows) ||
      (params.inner_product && !UseInnerProduct(x, threads, &rows))) {
    return LayerResult::kUnencodableRows;
  }

  const int32_t entry = order[0];
  std::vector<std::unique_ptr<SearchScratch>> scratch(threads);
  std::vector<std::pair<int32_t, int32_t>> back;  // (linked row, new row)
  std::vector<size_t> groups;
  for (size_t begin = 1; begin < n;) {
    const size_t end = std::min(n, begin + std::max<size_t>(1, begin / kBatchShare));
    OmpGuard guard;
#pragma omp parallel for schedule(dynamic, 4) num_threads(threads) if (end - begin > 1)
    for (int64_t i = int64_t(begin); i < int64_t(end); i++) {
      guard.Run([&] {
        std::unique_ptr<SearchScratch>& sc = scratch[omp_get_thread_num()];
        if (sc == nullptr) sc = std::make_unique<SearchScratch>();
        const int32_t row = order[i];
        SearchLayer(kernels, rows, *out, row, entry, size_t(params.ef), sc.get());
        kernels.prune(rows, row, sc->ids.data(), sc->ids.size(), params.degree, &sc->kernel,
                      links + size_t(row) * R);
      });
    }
    guard.Rethrow();

    // Every row the batch links gets the batch's rows that link it: into free slots, or else
    // through the selection rule over old and new links together.
    back.clear();
    for (size_t i = begin; i < end; i++) {
      const int32_t* row = links + size_t(order[i]) * R;
      for (size_t j = 0; j < R && row[j] >= 0; j++) back.emplace_back(row[j], order[i]);
    }
    std::sort(back.begin(), back.end());
    groups.clear();
    for (size_t t = 0; t < back.size(); t++) {
      if (t == 0 || back[t].first != back[t - 1].first) groups.push_back(t);
    }
    groups.push_back(back.size());
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads) if (groups.size() > 17)
    for (int64_t g = 0; g < int64_t(groups.size()) - 1; g++) {
      guard.Run([&] {
        const int32_t row = back[groups[g]].first;
        int32_t* to = links + size_t(row) * R;
        size_t len = 0;
        while (len < R && to[len] >= 0) len++;
        const size_t added = groups[g + 1] - groups[g];
        if (len + added <= R) {
          for (size_t t = groups[g]; t < groups[g + 1]; t++) to[len++] = back[t].second;
          return;
        }
        std::unique_ptr<SearchScratch>& sc = scratch[omp_get_thread_num()];
        if (sc == nullptr) sc = std::make_unique<SearchScratch>();
        sc->ids.assign(to, to + len);
        for (size_t t = groups[g]; t < groups[g + 1]; t++) sc->ids.push_back(back[t].second);
        kernels.prune(rows, row, sc->ids.data(), sc->ids.size(), params.degree, &sc->kernel, to);
      });
    }
    guard.Rethrow();
    begin = end;
  }
  return LayerResult::kBuilt;
}

}  // namespace pipnn
}  // namespace tenann
