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

#include "tenann/searcher/faiss_ivf_rabitq_ann_searcher.h"

#include <algorithm>
#include <limits>
#include <memory>

#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/searcher/internal/ivf_search_util.h"

namespace tenann {

FaissIvfRaBitQAnnSearcher::FaissIvfRaBitQAnnSearcher(const IndexMeta& meta) : AnnSearcher(meta) {
  FetchParameters(meta, &search_params_);
}

FaissIvfRaBitQAnnSearcher::~FaissIvfRaBitQAnnSearcher() = default;

std::vector<float> FaissIvfRaBitQAnnSearcher::TransformQuery(PrimitiveSeqView query_vector) const {
  std::vector<float> normalized;
  const float* x = PrepareCosineQuery(reinterpret_cast<const float*>(query_vector.data),
                                      query_vector.size, &normalized);
  const float* xt = transform_->apply_chain(ANN_SEARCHER_QUERY_COUNT, x);
  std::unique_ptr<const float[]> del(xt == x ? nullptr : xt);
  return {xt, xt + ivf_->d};
}

float FaissIvfRaBitQAnnSearcher::ProbeLists(std::vector<float>* x, size_t nprobe,
                                            ProbedLists* probed) const {
  const size_t lists = std::min(nprobe, ivf_->nlist);
  T_CHECK_GT(lists, 0);
  probed->ids.resize(lists);
  probed->distances.resize(lists);
  ivf_->quantizer->search(ANN_SEARCHER_QUERY_COUNT, x->data(), lists, probed->distances.data(),
                          probed->ids.data());
  ivf_->invlists->prefetch_lists(probed->ids.data(), static_cast<int>(lists));
  if (physical_metric_ != MetricType::kInnerProduct || probed->ids[0] < 0) return 1.0f;

  // For the nearest list, whose rows are the likeliest results. A query of another length probes
  // the same lists.
  std::vector<float> centroid(ivf_->d);
  ivf_->quantizer->reconstruct(probed->ids[0], centroid.data());
  const float scale = rabitq::InnerProductQueryScale(ivf_->d, x->data(), centroid.data());
  for (float& v : *x) v *= scale;
  for (float& v : probed->distances) v *= scale;
  return scale;
}

void FaissIvfRaBitQAnnSearcher::AnnSearch(PrimitiveSeqView query_vector, int64_t k,
                                          int64_t* result_ids, uint8_t* result_distances,
                                          const IdFilter* id_filter) {
  try {
    CheckSearchable(query_vector, IndexType::kFaissIvfRaBitQ);
    auto* scores = reinterpret_cast<float*>(result_distances);
    if (!ivf_->is_trained) {
      // An index built without rows has no centroids; faiss refuses to search it.
      std::fill(result_ids, result_ids + k, -1);
      std::fill(scores, scores + k,
                physical_metric_ == MetricType::kInnerProduct ? std::numeric_limits<float>::lowest()
                                                              : std::numeric_limits<float>::max());
      return;
    }

    auto params = PrepareIvfParams<faiss::IVFRaBitQSearchParameters>(search_params_, id_filter);
    params.ivf.qb = static_cast<uint8_t>(search_params_.rabitq_query_bits);
    std::vector<float> x = TransformQuery(query_vector);
    ProbedLists probed;
    const float scale = ProbeLists(&x, search_params_.nprobe, &probed);
    ivf_->search_preassigned(ANN_SEARCHER_QUERY_COUNT, x.data(), k, probed.ids.data(),
                             probed.distances.data(), scores, result_ids, /*store_pairs=*/false,
                             &params.ivf);
    if (scale != 1.0f) {
      for (int64_t i = 0; i < k; i++) {
        if (result_ids[i] >= 0) scores[i] /= scale;
      }
    }
    FinalizeScores(result_ids, scores, k, physical_metric_);
  }
  CATCH_FAISS_ERROR
}

void FaissIvfRaBitQAnnSearcher::RangeSearch(PrimitiveSeqView query_vector, float range,
                                            int64_t limit, ResultOrder result_order,
                                            std::vector<int64_t>* result_ids,
                                            std::vector<float>* result_distances,
                                            const IdFilter* id_filter) {
  try {
    CheckSearchable(query_vector, IndexType::kFaissIvfRaBitQ);
    T_CHECK_NOTNULL(result_ids);
    T_CHECK_NOTNULL(result_distances);
    const float radius = PrepareRange(range, result_order, physical_metric_);

    result_ids->clear();
    result_distances->clear();
    if (!ivf_->is_trained) return;

    auto params = PrepareIvfParams<faiss::IVFRaBitQSearchParameters>(search_params_, id_filter);
    params.ivf.qb = static_cast<uint8_t>(search_params_.rabitq_query_bits);
    std::vector<float> x = TransformQuery(query_vector);
    ProbedLists probed;
    const float scale = ProbeLists(&x, search_params_.nprobe, &probed);
    faiss::RangeSearchResult found(ANN_SEARCHER_QUERY_COUNT);
    ivf_->range_search_preassigned(ANN_SEARCHER_QUERY_COUNT, x.data(), radius * scale,
                                   probed.ids.data(), probed.distances.data(), &found,
                                   /*store_pairs=*/false, &params.ivf);

    TakeBestResults(found, limit, physical_metric_, result_ids, result_distances);
    for (float& score : *result_distances) score /= scale;
    FinalizeScores(result_ids->data(), result_distances->data(), result_distances->size(),
                   physical_metric_);
  }
  CATCH_FAISS_ERROR
}

void FaissIvfRaBitQAnnSearcher::OnSearchParamItemChange(const std::string& key, const json& value) {
  try {
    if (key == FaissIvfRaBitQSearchParams::nprobe_key) {
      search_params_.nprobe = value.get<FaissIvfRaBitQSearchParams::nprobe_type>();
      search_params_.Validate();
      return;
    }
    if (key == FaissIvfRaBitQSearchParams::max_codes_key) {
      search_params_.max_codes = value.get<FaissIvfRaBitQSearchParams::max_codes_type>();
      search_params_.Validate();
      return;
    }
    if (key == FaissIvfRaBitQSearchParams::rabitq_query_bits_key) {
      auto params = search_params_;
      params.rabitq_query_bits = value.get<FaissIvfRaBitQSearchParams::rabitq_query_bits_type>();
      params.Validate();
      search_params_ = params;
      return;
    }
  } catch (json::exception& e) {
    T_LOG(ERROR) << "failed to get IVF-RaBitQ search parameter from json: " << e.what();
  }
  T_LOG(ERROR) << "unsupported IVF-RaBitQ search parameter: " << key;
}

void FaissIvfRaBitQAnnSearcher::OnIndexLoaded() {
  auto* faiss_index = static_cast<faiss::Index*>(index_ref_->index_raw());
  auto [transform, ivf] = faiss_util::CheckAndUnpackIvfRaBitQ(faiss_index);
  transform_ = transform;
  ivf_ = ivf;
  physical_metric_ = CheckedMetric(*ivf, static_cast<MetricType>(common_params_.metric_type));
}

}  // namespace tenann
