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

#include "tenann/searcher/faiss_ivf_pq_ann_searcher.h"

#include "faiss/IndexIVFPQ.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/index_ivfpq.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/searcher/internal/ivf_search_util.h"

namespace tenann {

namespace {

// Top-k search does not read range_search_confidence.
PreparedIvfParams<IndexIvfPqSearchParameters> PrepareParams(
    const FaissIvfPqSearchParams& search_params, const IdFilter* id_filter) {
  auto params = PrepareIvfParams<IndexIvfPqSearchParameters>(search_params, id_filter);
  params.ivf.polysemous_ht = search_params.polysemous_ht;
  params.ivf.scan_table_threshold = search_params.scan_table_threshold;
  params.ivf.range_search_confidence = search_params.range_search_confidence;
  return params;
}

}  // namespace

FaissIvfPqAnnSearcher::FaissIvfPqAnnSearcher(const IndexMeta& meta) : AnnSearcher(meta) {
  FetchParameters(meta, &search_params_);
}

FaissIvfPqAnnSearcher::~FaissIvfPqAnnSearcher() = default;

void FaissIvfPqAnnSearcher::AnnSearch(PrimitiveSeqView query_vector, int64_t k, int64_t* result_ids,
                                      uint8_t* result_distances, const IdFilter* id_filter) {
  try {
    CheckSearchable(query_vector, IndexType::kFaissIvfPq);
    const auto params = PrepareParams(search_params_, id_filter);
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

void FaissIvfPqAnnSearcher::RangeSearch(PrimitiveSeqView query_vector, float range, int64_t limit,
                                        ResultOrder result_order, std::vector<int64_t>* result_ids,
                                        std::vector<float>* result_distances,
                                        const IdFilter* id_filter) {
  try {
    CheckSearchable(query_vector, IndexType::kFaissIvfPq);
    const float radius = PrepareRange(range, result_order, physical_metric_);
    VLOG(VERBOSE_DEBUG) << "range: " << range << ", limit: " << limit;

    const auto params = PrepareParams(search_params_, id_filter);
    std::vector<float> normalized;
    const float* x = PrepareCosineQuery(reinterpret_cast<const float*>(query_vector.data),
                                        query_vector.size, &normalized);
    // A pre-transform, if the index has one, passes the parameters on to IndexIvfPq::range_search.
    const auto* index = static_cast<const faiss::Index*>(index_ref_->index_raw());
    faiss::RangeSearchResult found(ANN_SEARCHER_QUERY_COUNT);
    index->range_search(ANN_SEARCHER_QUERY_COUNT, x, radius, &found, &params.ivf);

    TakeBestResults(found, limit, physical_metric_, result_ids, result_distances);
    FinalizeScores(result_ids->data(), result_distances->data(), result_distances->size(),
                   physical_metric_);
  }
  CATCH_FAISS_ERROR
}

void FaissIvfPqAnnSearcher::OnSearchParamItemChange(const std::string& key, const json& value) {
  try {
    if (key == FaissIvfPqSearchParams::nprobe_key) {
      search_params_.nprobe = value.get<FaissIvfPqSearchParams::nprobe_type>();
      return;
    }

    if (key == FaissIvfPqSearchParams::max_codes_key) {
      search_params_.max_codes = value.get<FaissIvfPqSearchParams::max_codes_type>();
      return;
    }

    if (key == FaissIvfPqSearchParams::scan_table_threshold_key) {
      search_params_.scan_table_threshold =
          value.get<FaissIvfPqSearchParams::scan_table_threshold_type>();
      return;
    }

    if (key == FaissIvfPqSearchParams::polysemous_ht_key) {
      search_params_.polysemous_ht = value.get<FaissIvfPqSearchParams::polysemous_ht_type>();
      return;
    }

    if (key == FaissIvfPqSearchParams::range_search_confidence_key) {
      search_params_.range_search_confidence =
          value.get<FaissIvfPqSearchParams::range_search_confidence_type>();
      return;
    }
  } catch (json::exception& e) {
    T_LOG(ERROR) << "failed to get search parameter from json: " << e.what();
  }

  T_LOG(ERROR) << "unsupport search parameter: " << key;
};

void FaissIvfPqAnnSearcher::OnIndexLoaded() {
  auto* faiss_index = static_cast<faiss::Index*>(index_ref_->index_raw());
  auto [_, ivfpq] = faiss_util::CheckAndUnpackIvfPq(faiss_index, &common_params_);
  physical_metric_ = CheckedMetric(*ivfpq, static_cast<MetricType>(common_params_.metric_type));
}

}  // namespace tenann
