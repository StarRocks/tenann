/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#include "tenann/searcher/internal/ivf_search_util.h"

#include <algorithm>
#include <queue>

#include "tenann/index/internal/metric_util.h"

namespace tenann {

void TakeBestResults(const faiss::RangeSearchResult& found, int64_t limit,
                     MetricType physical_metric, std::vector<int64_t>* ids,
                     std::vector<float>* scores) {
  const int64_t num_found = found.lims[1];
  const int64_t num_kept = limit < 0 ? num_found : std::min(num_found, limit);
  ids->resize(num_kept);
  scores->resize(num_kept);
  if (num_kept == 0) return;

  // Orders the best first, so the heap has the worst of the kept results on top.
  const bool is_similarity = physical_metric == MetricType::kInnerProduct;
  auto better = [&found, is_similarity](int64_t left, int64_t right) {
    const float l = found.distances[left];
    const float r = found.distances[right];
    if (l != r) return is_similarity ? l > r : l < r;
    return found.labels[left] < found.labels[right];
  };
  std::priority_queue<int64_t, std::vector<int64_t>, decltype(better)> kept(better);
  for (int64_t i = 0; i < num_found; ++i) {
    kept.push(i);
    if (static_cast<int64_t>(kept.size()) > num_kept) kept.pop();
  }
  for (int64_t i = num_kept - 1; i >= 0; --i) {
    (*ids)[i] = found.labels[kept.top()];
    (*scores)[i] = found.distances[kept.top()];
    kept.pop();
  }
}

MetricType CheckedMetric(const faiss::IndexIVF& ivf, MetricType logical_metric) {
  T_CHECK_NOTNULL(ivf.quantizer);
  T_CHECK_EQ(ivf.metric_type, ivf.quantizer->metric_type)
      << "IVF metric does not match its coarse quantizer metric";
  const MetricType physical_metric = FromFaissMetric(ivf.metric_type);
  ValidateLoadedMetric(logical_metric, physical_metric);
  return physical_metric;
}

}  // namespace tenann
