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
#include <queue>

#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/metric_util.h"
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/searcher/internal/id_filter_adapter.h"

namespace tenann {

FaissIvfRaBitQAnnSearcher::FaissIvfRaBitQAnnSearcher(const IndexMeta& meta) : AnnSearcher(meta) {
  FetchParameters(meta, &search_params_);
}

FaissIvfRaBitQAnnSearcher::~FaissIvfRaBitQAnnSearcher() = default;

const float* FaissIvfRaBitQAnnSearcher::TransformQuery(PrimitiveSeqView query_vector,
                                                       std::vector<float>* normalized,
                                                       std::vector<float>* transformed) const {
  const float* x = PrepareCosineQuery(reinterpret_cast<const float*>(query_vector.data),
                                      query_vector.size, normalized);
  return rabitq::ApplyChainToOne(*static_cast<const faiss::IndexPreTransform*>(faiss_transform_), x,
                                 transformed);
}

float FaissIvfRaBitQAnnSearcher::ProbeLists(const float** x, size_t nprobe, ProbedLists* probed,
                                            std::vector<float>* scaled) const {
  const auto* ivf = static_cast<const faiss::IndexIVFRaBitQ*>(faiss_ivf_);
  const size_t lists = std::min(nprobe, ivf->nlist);
  T_CHECK_GT(lists, 0);
  probed->ids.resize(lists);
  probed->distances.resize(lists);
  ivf->quantizer->search(ANN_SEARCHER_QUERY_COUNT, *x, lists, probed->distances.data(),
                         probed->ids.data());
  ivf->invlists->prefetch_lists(probed->ids.data(), static_cast<int>(lists));
  if (physical_metric_ != MetricType::kInnerProduct || probed->ids[0] < 0) return 1.0f;

  // For the nearest list, whose rows are the likeliest results. A query of another length probes
  // the same lists.
  std::vector<float> centroid(ivf->d);
  ivf->quantizer->reconstruct(probed->ids[0], centroid.data());
  const float scale = rabitq::InnerProductQueryScale(ivf->d, *x, centroid.data());
  scaled->assign(*x, *x + ivf->d);
  for (float& v : *scaled) v *= scale;
  for (float& v : probed->distances) v *= scale;
  *x = scaled->data();
  return scale;
}

void FaissIvfRaBitQAnnSearcher::AnnSearch(PrimitiveSeqView query_vector, int64_t k,
                                          int64_t* result_ids, const IdFilter* id_filter) {
  std::vector<float> distances(k);
  AnnSearch(query_vector, k, result_ids, reinterpret_cast<uint8_t*>(distances.data()), id_filter);
}

void FaissIvfRaBitQAnnSearcher::AnnSearch(PrimitiveSeqView query_vector, int64_t k,
                                          int64_t* result_ids, uint8_t* result_distances,
                                          const IdFilter* id_filter) {
  try {
    T_CHECK_NOTNULL(index_ref_);
    T_CHECK_EQ(index_ref_->index_type(), IndexType::kFaissIvfRaBitQ);
    T_CHECK_EQ(query_vector.elem_type, PrimitiveType::kFloatType);
    auto* distances = reinterpret_cast<float*>(result_distances);
    const auto* ivf = static_cast<const faiss::IndexIVFRaBitQ*>(faiss_ivf_);
    if (!ivf->is_trained) {
      // An index built without rows has no centroids; faiss refuses to search it.
      std::fill(result_ids, result_ids + k, -1);
      std::fill(distances, distances + k,
                physical_metric_ == MetricType::kInnerProduct ? std::numeric_limits<float>::lowest()
                                                              : std::numeric_limits<float>::max());
      return;
    }

    faiss::SearchParametersIVF faiss_search_parameters;
    faiss_search_parameters.nprobe = search_params_.nprobe;
    faiss_search_parameters.max_codes = search_params_.max_codes;
    std::shared_ptr<IdFilterAdapter> id_filter_adapter;
    if (id_filter != nullptr) {
      id_filter_adapter = IdFilterAdapterFactory::CreateIdFilterAdapter(id_filter);
      faiss_search_parameters.sel = id_filter_adapter.get();
    }
    VLOG(VERBOSE_DEBUG) << "nprobe: " << faiss_search_parameters.nprobe;

    std::vector<float> normalized;
    std::vector<float> transformed;
    const float* xt = TransformQuery(query_vector, &normalized, &transformed);
    ProbedLists probed;
    std::vector<float> scaled;
    const float scale = ProbeLists(&xt, search_params_.nprobe, &probed, &scaled);
    ivf->search_preassigned(ANN_SEARCHER_QUERY_COUNT, xt, k, probed.ids.data(),
                            probed.distances.data(), distances, result_ids, /*store_pairs=*/false,
                            &faiss_search_parameters);
    if (scale != 1.0f) {
      for (int64_t i = 0; i < k; i++) {
        if (result_ids[i] >= 0) distances[i] /= scale;
      }
    }
    FinalizeScores(result_ids, distances, k, physical_metric_);
  }
  CATCH_FAISS_ERROR
}

void FaissIvfRaBitQAnnSearcher::RangeSearch(PrimitiveSeqView query_vector, float range,
                                            int64_t limit, ResultOrder result_order,
                                            std::vector<int64_t>* result_ids,
                                            std::vector<float>* result_distances,
                                            const IdFilter* id_filter) {
  try {
    T_CHECK_NOTNULL(index_ref_);
    T_CHECK_NOTNULL(result_ids);
    T_CHECK_NOTNULL(result_distances);
    T_CHECK_EQ(index_ref_->index_type(), IndexType::kFaissIvfRaBitQ);
    T_CHECK_EQ(query_vector.elem_type, PrimitiveType::kFloatType);

    float radius = range;
    if (common_params_.metric_type == MetricType::kCosineSimilarity) {
      radius = PrepareCosineRange(range, physical_metric_);
      T_CHECK(result_order == ResultOrder::kDescending)
          << "only descending order is allowed for cosine similarity range search";
    } else if (common_params_.metric_type == MetricType::kInnerProduct) {
      T_CHECK(result_order == ResultOrder::kDescending)
          << "only descending order is allowed for inner product range search";
    } else if (common_params_.metric_type == MetricType::kL2Distance) {
      T_CHECK(result_order == ResultOrder::kAscending)
          << "only ascending order is allowed for L2 distance range search";
    } else {
      T_CHECK(false) << "IVF-RaBitQ range search only supports L2 distance, cosine similarity, "
                        "and inner product";
    }

    result_ids->clear();
    result_distances->clear();
    const auto* ivf = static_cast<const faiss::IndexIVFRaBitQ*>(faiss_ivf_);
    if (!ivf->is_trained) return;

    faiss::SearchParametersIVF faiss_search_parameters;
    faiss_search_parameters.nprobe = search_params_.nprobe;
    faiss_search_parameters.max_codes = search_params_.max_codes;
    std::shared_ptr<IdFilterAdapter> id_filter_adapter;
    if (id_filter != nullptr) {
      id_filter_adapter = IdFilterAdapterFactory::CreateIdFilterAdapter(id_filter);
      faiss_search_parameters.sel = id_filter_adapter.get();
    }

    std::vector<float> normalized;
    std::vector<float> transformed;
    const float* xt = TransformQuery(query_vector, &normalized, &transformed);
    faiss::RangeSearchResult results(ANN_SEARCHER_QUERY_COUNT);
    ProbedLists probed;
    std::vector<float> scaled;
    const float scale = ProbeLists(&xt, search_params_.nprobe, &probed, &scaled);
    ivf->range_search_preassigned(ANN_SEARCHER_QUERY_COUNT, xt, radius * scale, probed.ids.data(),
                                  probed.distances.data(), &results, /*store_pairs=*/false,
                                  &faiss_search_parameters);

    // The best `limit` results, best first, ties broken by id as IVF-SQ does.
    const int64_t num_results = results.lims[1];
    const int64_t num_preserved = limit < 0 ? num_results : std::min(num_results, limit);
    result_ids->resize(num_preserved);
    result_distances->resize(num_preserved);
    if (num_preserved == 0) return;
    const bool is_similarity = physical_metric_ == MetricType::kInnerProduct;
    auto better_last = [&results, is_similarity](int64_t left, int64_t right) {
      if (results.distances[left] != results.distances[right]) {
        return is_similarity ? results.distances[left] > results.distances[right]
                             : results.distances[left] < results.distances[right];
      }
      return results.labels[left] < results.labels[right];
    };
    std::priority_queue<int64_t, std::vector<int64_t>, decltype(better_last)> heap(better_last);
    for (int64_t i = 0; i < num_results; ++i) {
      heap.push(i);
      if (static_cast<int64_t>(heap.size()) > num_preserved) heap.pop();
    }
    std::vector<int64_t> indices(num_preserved);
    for (int64_t i = num_preserved; i > 0; --i) {
      indices[i - 1] = heap.top();
      heap.pop();
    }
    for (int64_t i = 0; i < num_preserved; ++i) {
      (*result_ids)[i] = results.labels[indices[i]];
      (*result_distances)[i] = results.distances[indices[i]] / scale;
    }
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
  } catch (json::exception& e) {
    T_LOG(ERROR) << "failed to get IVF-RaBitQ search parameter from json: " << e.what();
  }
  T_LOG(ERROR) << "unsupported IVF-RaBitQ search parameter: " << key;
}

void FaissIvfRaBitQAnnSearcher::OnSearchParamsChange(const json& value) {
  for (auto it = value.begin(); it != value.end(); ++it) {
    OnSearchParamItemChange(it.key(), it.value());
  }
}

void FaissIvfRaBitQAnnSearcher::OnIndexLoaded() {
  auto* faiss_index = static_cast<faiss::Index*>(index_ref_->index_raw());
  auto [transform, ivf] = faiss_util::CheckAndUnpackIvfRaBitQ(faiss_index);
  T_CHECK_NOTNULL(ivf->quantizer);
  T_CHECK_EQ(ivf->metric_type, ivf->quantizer->metric_type)
      << "IVF-RaBitQ metric does not match its coarse quantizer metric";
  faiss_transform_ = transform;
  faiss_ivf_ = ivf;
  physical_metric_ = FromFaissMetric(ivf->metric_type);
  ValidateLoadedMetric(static_cast<MetricType>(common_params_.metric_type), physical_metric_);
}

}  // namespace tenann
