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

#pragma once

#include <memory>
#include <vector>

#include "faiss/IndexIVF.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "tenann/common/logging.h"
#include "tenann/searcher/internal/id_filter_adapter.h"
#include "tenann/store/index_type.h"

namespace tenann {

/// The faiss parameters of one search of an IVF index.
template <typename FaissParams>
struct PreparedIvfParams {
  FaissParams ivf;
  // What ivf.sel points to.
  std::shared_ptr<IdFilterAdapter> id_filter;
};

/// Sets what all IVF indexes have: the lists to probe, the codes to visit and the id filter.
template <typename FaissParams, typename SearchParams>
PreparedIvfParams<FaissParams> PrepareIvfParams(const SearchParams& search_params,
                                                const IdFilter* id_filter) {
  PreparedIvfParams<FaissParams> params;
  params.ivf.nprobe = search_params.nprobe;
  params.ivf.max_codes = search_params.max_codes;
  if (id_filter != nullptr) {
    params.id_filter = IdFilterAdapterFactory::CreateIdFilterAdapter(id_filter);
    params.ivf.sel = params.id_filter.get();
  }
  VLOG(VERBOSE_DEBUG) << "nprobe: " << params.ivf.nprobe << ", max_codes: " << params.ivf.max_codes;
  return params;
}

/// Takes the best `limit` results of a range search with one query, or all if it is negative, best
/// first and ties by id. Whether the largest or the smallest scores are the best follows from the
/// metric they were computed by.
void TakeBestResults(const faiss::RangeSearchResult& found, int64_t limit,
                     MetricType physical_metric, std::vector<int64_t>* ids,
                     std::vector<float>* scores);

/// The metric of a loaded IVF index, after checking that its coarse quantizer has the same and that
/// it can serve `logical_metric`.
MetricType CheckedMetric(const faiss::IndexIVF& ivf, MetricType logical_metric);

}  // namespace tenann
