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

#include "tenann/searcher/faiss_hnsw_ann_searcher.h"

#include <algorithm>
#include <memory>
#include <vector>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/MetricType.h"
#include "faiss/impl/DistanceComputer.h"
#include "faiss/impl/FaissException.h"
#include "faiss/impl/HNSW.h"
#include "faiss/impl/VisitedTable.h"
#include "faiss/impl/hnsw/MinimaxHeap.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/metric_util.h"
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/searcher/internal/id_filter_adapter.h"
#include "tenann/store/index_meta.h"
#include "tenann/util/distance_util.h"

namespace tenann {

namespace detail {
using namespace faiss;
// faiss >= 1.13 moved MinimaxHeap out of HNSW and templated it on the heap
// comparator. faiss::MinimaxHeap is the CMax (smaller-is-better) instantiation,
// which is what the traversal below expects: similarity metrics are handled by
// negating distances in storage_distance_computer().
using MinimaxHeap = faiss::MinimaxHeap;
using storage_idx_t = HNSW::storage_idx_t;

/** Copied from faiss/IndexHNSW.cpp */
// HNSW graph traversal assumes "smaller is closer". A similarity metric (inner product)
// is the other way round, so faiss wraps its distance computer in a NegativeDistanceComputer
// and flips the sign back once the search is done. Callers that hand a radius to this
// computer must negate it too, and must negate the distances it produces back before
// returning them -- see IndexHnswRangeSearch below.
DistanceComputer* storage_distance_computer(const faiss::Index* storage) {
  if (is_similarity_metric(storage->metric_type)) {
    return new NegativeDistanceComputer(storage->get_distance_computer());
  } else {
    return storage->get_distance_computer();
  }
}

/** Copied from faiss/impl/HNSW.cpp */
/// greedily update a nearest vector at a given level
void greedy_update_nearest(const HNSW& hnsw, DistanceComputer& qdis, int level,
                           storage_idx_t& nearest, float& d_nearest) {
  for (;;) {
    storage_idx_t prev_nearest = nearest;

    size_t begin, end;
    hnsw.neighbor_range(nearest, level, &begin, &end);
    for (size_t i = begin; i < end; i++) {
      storage_idx_t v = hnsw.neighbors[i];
      if (v < 0) break;
      float dis = qdis(v);
      if (dis < d_nearest) {
        nearest = v;
        d_nearest = dis;
      }
    }
    if (nearest == prev_nearest) {
      return;
    }
  }
}

/** Ported from faiss/impl/HNSW.cpp */
/**
 * @brief Range search based on HNSW without result number limit.
 *
 * Assuming the number of results for a range query is k, this
 * algorithm is equivalent to an efficient Top-$k$ search. Therefore, this algorithm is suitable for
 * cases where the number of results is relatively small (i.e., radius is small). When the number of
 * results is very large, the efficiency of this algorithm may deteriorate rapidly, even worse than
 * brute-force search. Therefore, you should carefully use this algorithm based on your specific
 * application scenario.
 *
 * @param hnsw Faiss HNSW structure
 * @param qdis The distance computer
 * @param radius Distance limit
 * @param k Limit of the results, if [[k]] is given as a positive number, only top-k results
 * will be preserved. If [[k]] is given as zero or a negative number,
 * @param I Result indices
 * @param D Result distances
 * @param candidates Candidates that the search starts with
 * @param vt Visit table
 * @param level Graph level to search
 * @param result Range search results
 * @param params Search params
 * @return int Number of results
 */
void HnswRangeSearchFromCandidates(const HNSW& hnsw, DistanceComputer& qdis, float radius,
                                   std::priority_queue<HNSW::Node>* results,
                                   MinimaxHeap& candidates, VisitedTable& vt, int level,
                                   const SearchParametersHNSW* params = nullptr) {
  int ndis = 0;

  // can be overridden by search params
  int efSearch = params ? params->efSearch : hnsw.efSearch;
  const IDSelector* sel = params ? params->sel : nullptr;

  for (int i = 0; i < candidates.size(); i++) {
    storage_idx_t v1 = candidates.ids[i];
    float d = candidates.dis[i];
    FAISS_ASSERT(v1 >= 0);
    if (!sel || sel->is_member(v1)) {
      if (d <= radius) {
        results->emplace(d, v1);
      }
    }
    vt.set(v1);
  }

  int nstep = 0;

  while (candidates.size() > 0) {
    float d0 = 0;
    int v0 = candidates.pop_min(&d0);

    size_t begin, end;
    hnsw.neighbor_range(v0, level, &begin, &end);

    for (size_t j = begin; j < end; j++) {
      int v1 = hnsw.neighbors[j];
      if (v1 < 0) break;
      if (vt.get(v1)) {
        continue;
      }
      vt.set(v1);
      ndis++;
      float d = qdis(v1);
      if (!sel || sel->is_member(v1)) {
        if (d <= radius) {
          results->emplace(d, v1);
        }
      }
      candidates.push(v1, d);
    }

    nstep++;
    if (nstep > efSearch) {
      break;
    }
  }
}

void IndexHnswRangeSearch(const IndexHNSW& index, idx_t n, const float* x, float radius,
                          int64_t limit, std::vector<idx_t>* result_ids,
                          std::vector<float>* result_distances,
                          const SearchParametersHNSW* params = nullptr) {
  T_CHECK_EQ(n, 1) << "batch search is not supported now, only 1 query vector is allowed";
  int64_t efSearch = params ? params->efSearch : index.hnsw.efSearch;
  int64_t ef = std::max(efSearch, limit);

  if (index.hnsw.entry_point == -1) {
    return;
  }

  // For a similarity metric (inner product) `radius` is a LOWER bound on the score and the
  // results come back in descending order; for a distance metric it is an upper bound and
  // they come back ascending. The two branches below reach that convention differently, so
  // each has to be adjusted separately.
  const bool is_similarity = is_similarity_metric(index.storage->metric_type);

  // faiss >= 1.13 turned VisitedTable into an abstract base class; concrete tables
  // (hash-set or versioned-array based) are handed out by the factory.
  std::unique_ptr<VisitedTable> vt_holder = VisitedTable::create(index.ntotal);
  VisitedTable& vt = *vt_holder;

  if (limit > 0) {  // search top-ef nearest neighbors first, then perform post filtering based on
                    // the returned distances
    result_ids->resize(ef);
    result_distances->resize(ef);
    // index.search() already flips the sign back for a similarity metric, so the values here
    // are true inner products sorted descending -- keep the prefix that clears the threshold.
    index.search(n, x, ef, result_distances->data(), result_ids->data(), params);

    idx_t n = 0;
    for (idx_t i = 0; i < ef; i++) {
      if ((*result_ids)[i] < 0) {
        break;
      }
      const bool qualifies =
          is_similarity ? ((*result_distances)[i] >= radius) : ((*result_distances)[i] <= radius);
      if (qualifies) {
        n += 1;
      } else {
        break;
      }
    }
    auto resize = std::min(n, limit);
    result_ids->resize(resize);
    result_distances->resize(resize);
  } else {  // range search without result limit
    // Note: upper_beam and search_bounded_queue parameters were removed in FAISS 1.12.0

    DistanceComputer* p_dis = storage_distance_computer(index.storage);
    std::unique_ptr<DistanceComputer> del(p_dis);
    auto& dis = *p_dis;
    dis.set_query(x);

    // greedy search on upper levels
    storage_idx_t nearest = index.hnsw.entry_point;
    float d_nearest = dis(nearest);
    for (int level = index.hnsw.max_level; level >= 1; level--) {
      detail::greedy_update_nearest(index.hnsw, dis, level, nearest, d_nearest);
    }

    MinimaxHeap candidates(ef);
    candidates.push(nearest, d_nearest);

    // `dis` is the NegativeDistanceComputer for a similarity metric, so it yields -ip. The
    // threshold has to be negated to match: -ip <= -radius is exactly ip >= radius.
    std::priority_queue<HNSW::Node> result_queue;
    HnswRangeSearchFromCandidates(index.hnsw, dis, is_similarity ? -radius : radius, &result_queue,
                                  candidates, vt, 0, params);
    result_ids->resize(result_queue.size());
    result_distances->resize(result_queue.size());

    int i = result_queue.size() - 1;
    while (!result_queue.empty()) {
      auto [d, id] = result_queue.top();
      result_queue.pop();
      // Flip the sign back so this branch reports true inner products, matching both the
      // limit>0 branch above and faiss' own IndexHNSW::range_search. Skipping this leaves the
      // ordering intact while every reported score comes out negated -- a silent failure.
      (*result_distances)[i] = is_similarity ? -d : d;
      (*result_ids)[i] = id;
      i -= 1;
    }

    vt.advance();
  }
  return;
}

}  // namespace detail

namespace {

// E|x - x_hat|^2 of a scalar quantizer that rounds each component to one of 2^b - 1 equal steps of
// its trained range: the rounding error is uniform over a step, so each component carries
// step^2 / 12. Known from the trained ranges alone. 0 for any other quantizer.
float ExpectedSquaredError(const faiss::ScalarQuantizer& sq) {
  int bits = 0;
  bool uniform = false;
  switch (sq.qtype) {
    case faiss::ScalarQuantizer::QT_8bit:
      bits = 8;
      break;
    case faiss::ScalarQuantizer::QT_6bit:
      bits = 6;
      break;
    case faiss::ScalarQuantizer::QT_4bit:
      bits = 4;
      break;
    case faiss::ScalarQuantizer::QT_8bit_uniform:
      bits = 8, uniform = true;
      break;
    case faiss::ScalarQuantizer::QT_4bit_uniform:
      bits = 4, uniform = true;
      break;
    default:
      return 0.0f;
  }
  const double steps = (1 << bits) - 1;
  double error = 0;
  if (uniform) {
    T_CHECK_EQ(sq.trained.size(), 2u);
    const double step = sq.trained[1] / steps;
    error = sq.d * step * step / 12;
  } else {
    T_CHECK_EQ(sq.trained.size(), 2 * sq.d);
    for (size_t j = 0; j < sq.d; ++j) {
      const double step = sq.trained[sq.d + j] / steps;
      error += step * step / 12;
    }
  }
  return static_cast<float>(error);
}

}  // namespace

FaissHnswAnnSearcher::FaissHnswAnnSearcher(const IndexMeta& meta) : AnnSearcher(meta) {
  FetchParameters(meta, &search_params_);
}

FaissHnswAnnSearcher::~FaissHnswAnnSearcher() = default;

void FaissHnswAnnSearcher::AnnSearch(PrimitiveSeqView query_vector, int64_t k, int64_t* result_id,
                                     const IdFilter* id_filter) {
  std::vector<float> distances(k);
  AnnSearch(query_vector, k, result_id, reinterpret_cast<uint8_t*>(distances.data()), id_filter);
}

struct FaissHnswAnnSearcher::PreparedQuery {
  const float* x = nullptr;
  // What the query, and so every score, is multiplied by.
  float scale = 1.0f;

  // What x points into unless it is the caller's query.
  std::vector<float> normalized;
  std::unique_ptr<const float[]> transformed;
  std::vector<float> scaled;
};

struct FaissHnswAnnSearcher::PreparedParams {
  faiss::SearchParametersHNSW hnsw;
  // What hnsw.sel points to.
  std::shared_ptr<IdFilterAdapter> id_filter;
};

void FaissHnswAnnSearcher::CheckSearchable(const PrimitiveSeqView& query_vector) const {
  T_CHECK_NOTNULL(index_ref_);
  T_CHECK_EQ(index_ref_->index_type(), IndexType::kFaissHnsw);
  T_CHECK_EQ(query_vector.elem_type, PrimitiveType::kFloatType);
}

FaissHnswAnnSearcher::PreparedQuery FaissHnswAnnSearcher::PrepareQuery(
    const PrimitiveSeqView& query_vector) const {
  PreparedQuery query;
  query.x = PrepareCosineQuery(reinterpret_cast<const float*>(query_vector.data), query_vector.size,
                               &query.normalized);
  if (transform_ == nullptr) return query;

  const float* transformed = transform_->apply_chain(ANN_SEARCHER_QUERY_COUNT, query.x);
  if (transformed != query.x) query.transformed.reset(transformed);
  query.x = transformed;
  if (rabitq_center_ != nullptr && physical_metric_ == MetricType::kInnerProduct) {
    const size_t dim = hnsw_->d;
    query.scale = rabitq::InnerProductQueryScale(dim, query.x, rabitq_center_);
    query.scaled.assign(query.x, query.x + dim);
    for (float& v : query.scaled) v *= query.scale;
    query.x = query.scaled.data();
  }
  return query;
}

FaissHnswAnnSearcher::PreparedParams FaissHnswAnnSearcher::PrepareParams(
    const IdFilter* id_filter) const {
  PreparedParams params;
  params.hnsw.efSearch = search_params_.efSearch;
  params.hnsw.check_relative_distance = search_params_.check_relative_distance;
  if (id_filter != nullptr) {
    params.id_filter = IdFilterAdapterFactory::CreateIdFilterAdapter(id_filter, row_ids_);
    params.hnsw.sel = params.id_filter.get();
  }
  VLOG(VERBOSE_DEBUG) << "efSearch: " << params.hnsw.efSearch
                      << ", check_relative_distance: " << params.hnsw.check_relative_distance;
  return params;
}

void FaissHnswAnnSearcher::FinishResults(const PreparedQuery& query, int64_t* ids, float* scores,
                                         size_t n) const {
  // Slots without a result have the id -1 and keep faiss' score for them.
  if (query.scale != 1.0f) {
    for (size_t i = 0; i < n; i++) {
      if (ids[i] >= 0) scores[i] /= query.scale;
    }
  }
  if (row_ids_ != nullptr) {
    for (size_t i = 0; i < n; i++) {
      if (ids[i] >= 0) ids[i] = (*row_ids_)[ids[i]];
    }
  }
  FinalizeScores(ids, scores, n, physical_metric_);
}

void FaissHnswAnnSearcher::AnnSearch(PrimitiveSeqView query_vector, int64_t k, int64_t* result_ids,
                                     uint8_t* result_distances, const IdFilter* id_filter) {
  try {
    CheckSearchable(query_vector);
    const PreparedParams params = PrepareParams(id_filter);
    const PreparedQuery query = PrepareQuery(query_vector);
    auto* scores = reinterpret_cast<float*>(result_distances);
    hnsw_->search(ANN_SEARCHER_QUERY_COUNT, query.x, k, scores, result_ids, &params.hnsw);
    FinishResults(query, result_ids, scores, k);
  }
  CATCH_FAISS_ERROR
}

void FaissHnswAnnSearcher::RangeSearch(PrimitiveSeqView query_vector, float range, int64_t limit,
                                       ResultOrder result_order, std::vector<int64_t>* result_ids,
                                       std::vector<float>* result_distances,
                                       const IdFilter* id_filter) {
  try {
    CheckSearchable(query_vector);
    float radius = range;
    if (common_params_.metric_type == MetricType::kCosineSimilarity) {
      // An L2-backed cosine index compares against L2 distances, so the user-facing cosine
      // threshold has to be translated into the equivalent L2 bound. An inner-product-backed one
      // compares against cosine similarities directly and needs no translation -- and must not get
      // one, since the translation also inverts the direction of the bound.
      radius = PrepareCosineRange(range, physical_metric_);
      T_CHECK(result_order == ResultOrder::kDescending)
          << "only descending order is allowed for range search results based on cosine similarity";
    } else if (common_params_.metric_type == MetricType::kInnerProduct) {
      // Inner product is computed natively, so the threshold needs no translation: it is used
      // directly as a lower bound on the score. Being a similarity, results run descending.
      T_CHECK(result_order == ResultOrder::kDescending)
          << "only descending order is allowed for range search results based on inner product";
    } else if (common_params_.metric_type == MetricType::kL2Distance) {
      T_CHECK(result_order == ResultOrder::kAscending)
          << "only ascending order is allowed for range search with l2 distance";
    } else {
      T_LOG(ERROR) << "using unsupported distance metric, hnsw range search only supports l2 "
                      "distance, cosine similarity and inner product";
    }
    VLOG(VERBOSE_DEBUG) << "range: " << range << ", radius: " << radius << ", limit: " << limit
                        << ", result_order: " << result_order;

    const PreparedParams params = PrepareParams(id_filter);
    const PreparedQuery query = PrepareQuery(query_vector);
    detail::IndexHnswRangeSearch(*hnsw_, ANN_SEARCHER_QUERY_COUNT, query.x, radius * query.scale,
                                 limit, result_ids, result_distances, &params.hnsw);
    // An empty index leaves both as the caller passed them, maybe not of one size.
    FinishResults(query, result_ids->data(), result_distances->data(),
                  std::min(result_ids->size(), result_distances->size()));
  }
  CATCH_FAISS_ERROR
}

void FaissHnswAnnSearcher::OnSearchParamItemChange(const std::string& key, const json& value) {
  try {
    if (key == FaissHnswSearchParams::efSearch_key) {
      value.is_number_integer() && (search_params_.efSearch = value.get<int>());
      // T_LOG(INFO) << "here:: " << key;
    } else if (key == FaissHnswSearchParams::check_relative_distance_key) {
      value.is_boolean() && (search_params_.check_relative_distance = value.get<bool>());
      // T_LOG(INFO) << "here:: " << key;
    } else {
      T_LOG(WARNING) << "Unsupport search parameter: " << key;
    }
  }
  CATCH_JSON_ERROR
};

void FaissHnswAnnSearcher::OnSearchParamsChange(const json& value) {
  for (auto it = value.begin(); it != value.end(); ++it) {
    OnSearchParamItemChange(it.key(), it.value());
  }
}

void FaissHnswAnnSearcher::OnIndexLoaded() {
  // fetch and check faiss index here
  auto faiss_index = static_cast<faiss::Index*>(index_ref_->index_raw());
  auto [id_map, transform, hnsw] = faiss_util::CheckAndUnpackHnsw(faiss_index, &common_params_);
  row_ids_ = id_map != nullptr ? &id_map->id_map : nullptr;
  transform_ = transform;
  hnsw_ = hnsw;
  T_CHECK_NOTNULL(hnsw->storage);
  T_CHECK_EQ(hnsw->metric_type, hnsw->storage->metric_type)
      << "HNSW metric does not match its storage metric";
  physical_metric_ = FromFaissMetric(hnsw->storage->metric_type);
  ValidateLoadedMetric(static_cast<MetricType>(common_params_.metric_type), physical_metric_);
  rabitq_center_ = rabitq::CheckedCenter(*hnsw);
  cosine_l2_error_ = 0.0f;
  if (NeedsL2ToCosine(static_cast<MetricType>(common_params_.metric_type), physical_metric_)) {
    // An index that never got a row is untrained: it has no ranges, and no codes to correct.
    const auto* sq = dynamic_cast<const faiss::IndexScalarQuantizer*>(hnsw->storage);
    if (sq != nullptr && sq->is_trained) cosine_l2_error_ = ExpectedSquaredError(sq->sq);
  }
}

}  // namespace tenann
