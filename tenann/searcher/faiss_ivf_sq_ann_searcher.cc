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

#include "tenann/searcher/faiss_ivf_sq_ann_searcher.h"

#include "faiss/IndexIVF.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/searcher/internal/ivf_search_util.h"

namespace tenann {

FaissIvfSqAnnSearcher::FaissIvfSqAnnSearcher(const IndexMeta& meta) : AnnSearcher(meta) {
  FetchParameters(meta, &search_params_);
}

FaissIvfSqAnnSearcher::~FaissIvfSqAnnSearcher() = default;

void FaissIvfSqAnnSearcher::AnnSearch(PrimitiveSeqView query_vector, int64_t k, int64_t* result_ids,
                                      uint8_t* result_distances, const IdFilter* id_filter) {
  try {
    CheckSearchable(query_vector, IndexType::kFaissIvfSq);
    const auto params = PrepareIvfParams<faiss::SearchParametersIVF>(search_params_, id_filter);
    std::vector<float> normalized;
    const float* x = PrepareCosineQuery(reinterpret_cast<const float*>(query_vector.data),
                                        query_vector.size, &normalized);
    auto* scores = reinterpret_cast<float*>(result_distances);
    const auto* index = static_cast<const faiss::Index*>(index_ref_->index_raw());
    index->search(ANN_SEARCHER_QUERY_COUNT, x, k, scores, result_ids, &params.ivf);
    FinalizeScores(result_ids, scores, k, physical_metric_);
  }
  CATCH_FAISS_ERROR
}

void FaissIvfSqAnnSearcher::RangeSearch(PrimitiveSeqView query_vector, float range, int64_t limit,
                                        ResultOrder result_order, std::vector<int64_t>* result_ids,
                                        std::vector<float>* result_distances,
                                        const IdFilter* id_filter) {
  try {
    CheckSearchable(query_vector, IndexType::kFaissIvfSq);
    T_CHECK_NOTNULL(result_ids);
    T_CHECK_NOTNULL(result_distances);
    const float radius = PrepareRange(range, result_order, physical_metric_);

    const auto params = PrepareIvfParams<faiss::SearchParametersIVF>(search_params_, id_filter);
    std::vector<float> normalized;
    const float* x = PrepareCosineQuery(reinterpret_cast<const float*>(query_vector.data),
                                        query_vector.size, &normalized);
    const auto* index = static_cast<const faiss::Index*>(index_ref_->index_raw());
    faiss::RangeSearchResult found(ANN_SEARCHER_QUERY_COUNT);
    index->range_search(ANN_SEARCHER_QUERY_COUNT, x, radius, &found, &params.ivf);

    TakeBestResults(found, limit, physical_metric_, result_ids, result_distances);
    FinalizeScores(result_ids->data(), result_distances->data(), result_distances->size(),
                   physical_metric_);
  }
  CATCH_FAISS_ERROR
}

void FaissIvfSqAnnSearcher::OnSearchParamItemChange(const std::string& key, const json& value) {
  try {
    if (key == FaissIvfSqSearchParams::nprobe_key) {
      search_params_.nprobe = value.get<FaissIvfSqSearchParams::nprobe_type>();
      search_params_.Validate();
      return;
    }
    if (key == FaissIvfSqSearchParams::max_codes_key) {
      search_params_.max_codes = value.get<FaissIvfSqSearchParams::max_codes_type>();
      search_params_.Validate();
      return;
    }
  } catch (json::exception& e) {
    T_LOG(ERROR) << "failed to get IVF-SQ search parameter from json: " << e.what();
  }
  T_LOG(ERROR) << "unsupported IVF-SQ search parameter: " << key;
}

void FaissIvfSqAnnSearcher::OnIndexLoaded() {
  auto* faiss_index = static_cast<faiss::Index*>(index_ref_->index_raw());
  auto [_, ivf_sq] = faiss_util::CheckAndUnpackIvfSq(faiss_index, &common_params_);
  physical_metric_ = CheckedMetric(*ivf_sq, static_cast<MetricType>(common_params_.metric_type));
}

}  // namespace tenann
