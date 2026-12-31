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

#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexIVFPQ.h"
#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexScalarQuantizer.h"
#include "tenann/common/error.h"
#include "tenann/index/index.h"
#include "tenann/index/internal/index_ivfpq.h"
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/index/parameters.h"
#include "tenann/store/index_type.h"

namespace tenann {

namespace faiss_util {

template <typename TargetIndexType>
inline const TargetIndexType* checked_faiss_down_cast(const faiss::Index* index,
                                                      const char* target_name) {
  auto target_index = dynamic_cast<const TargetIndexType*>(index);
  T_CHECK(target_index != nullptr)
      << "cannot unpack faiss `" << target_name
      << "` from the type-erased pointer, either "
         "the given index meta or the in-memory index structure is broken";
  return target_index;
}

#define CHECKED_FAISS_DOWN_CAST(target_index_type, index) \
  checked_faiss_down_cast<target_index_type>((index), #target_index_type)

/************************************************************
 * Faiss HNSW index
 ************************************************************/

inline size_t EstimateHnswPqSdcBytes(int m_pq, int nbits_pq) {
  T_CHECK_GT(m_pq, 0);
  T_CHECK_GE(nbits_pq, 0);
  T_CHECK_LT(static_cast<size_t>(nbits_pq), std::numeric_limits<size_t>::digits);

  const size_t ksub = static_cast<size_t>(1) << nbits_pq;
  const size_t max = std::numeric_limits<size_t>::max();
  T_CHECK_LE(static_cast<size_t>(m_pq), max / ksub) << "SDC table size overflows size_t";
  size_t elements = static_cast<size_t>(m_pq) * ksub;
  T_CHECK_LE(elements, max / ksub) << "SDC table size overflows size_t";
  elements *= ksub;
  T_CHECK_LE(elements, max / sizeof(float)) << "SDC table size overflows size_t";
  return elements * sizeof(float);
}

/// Whether an HNSW index normalizes the rows it is given: for cosine, unless they are declared so.
inline bool HnswNormalizesRows(const VectorIndexCommonParams& common_params) {
  return common_params.metric_type == MetricType::kCosineSimilarity &&
         !common_params.is_vector_normed;
}

inline std::string GetHnswRepr(const VectorIndexCommonParams& common_params,
                               const FaissHnswIndexParams& index_params,
                               bool use_custom_rowid = false) {
  std::ostringstream oss;

  if (use_custom_rowid) {
    oss << "IDMap,";
  }

  if (HnswNormalizesRows(common_params)) {
    oss << "L2Norm,";
  }

  oss << "HNSW" << index_params.M;

  // Append quantizer suffix. faiss' index_factory accepts both "," and "_"
  // as the separator between the HNSW prefix and the storage quantizer; we
  // use "," for consistency with other factory strings in this file (e.g. IVFPQ).
  switch (static_cast<ScalarQuantizerType>(index_params.quantizer)) {
    case ScalarQuantizerType::kSQ4:
      oss << ",SQ4";
      break;
    case ScalarQuantizerType::kSQ8:
      oss << ",SQ8";
      break;
    case ScalarQuantizerType::kPQ:
      oss << ",PQ" << index_params.m_pq;
      // faiss' PQ pattern is "PQ<m>(x<nbits>)?"; the nbits suffix is only
      // required when it differs from the default of 8.
      if (index_params.nbits_pq != 8) {
        oss << "x" << index_params.nbits_pq;
      }
      // HNSW uses PQ's symmetric distance table for graph construction, not
      // polysemous codes. Skip the unrelated L2-only permutation training.
      oss << "np";
      break;
    case ScalarQuantizerType::kFlat:
      break;
    case ScalarQuantizerType::kRaBitQ:
      T_CHECK(false) << "faiss has no factory string for an HNSW over RaBitQ codes";
      break;
    default:
      T_CHECK(false) << "invalid HNSW quantizer value: " << index_params.quantizer;
  }

  return oss.str();
}

inline std::tuple<const faiss::IndexIDMap*, const faiss::IndexPreTransform*,
                  const faiss::IndexHNSW*>
CheckAndUnpackHnsw(const faiss::Index* index, const VectorIndexCommonParams* common_params) {
  const faiss::Index* sub_index = index;

  const faiss::IndexPreTransform* transform = nullptr;
  const faiss::IndexIDMap* id_map = nullptr;

  if (id_map = dynamic_cast<const faiss::IndexIDMap*>(sub_index)) {
    T_LOG(DEBUG) << " Parse Index as type faiss::IndexIDMap.";
    sub_index = id_map->index;
  }

  // If [common_params] is provided, the [index] should be consistent with it. For example, if
  // `common_params->metric_type == MetricType::kCosineSimilarity` and
  // `!common_params->is_vector_normed` are satisfied, the [index] must be of type
  // `faiss::IndexPreTransform`.
  if (common_params != nullptr && HnswNormalizesRows(*common_params)) {
    transform = CHECKED_FAISS_DOWN_CAST(faiss::IndexPreTransform, sub_index);
    sub_index = transform->index;
  } else if (transform = dynamic_cast<const faiss::IndexPreTransform*>(sub_index)) {
    T_LOG(DEBUG) << " Parse Index as faiss::IndexPreTransform.";
    sub_index = transform->index;
  }

  auto hnsw = CHECKED_FAISS_DOWN_CAST(faiss::IndexHNSW, sub_index);

  return std::make_tuple(id_map, transform, hnsw);
}

inline std::tuple<faiss::IndexIDMap*, faiss::IndexPreTransform*, faiss::IndexHNSW*>
CheckAndUnpackHnswMutable(faiss::Index* index, const VectorIndexCommonParams* common_params) {
  auto [id_map, transform, hnsw] = CheckAndUnpackHnsw(index, common_params);
  return std::make_tuple(const_cast<faiss::IndexIDMap*>(id_map),
                         const_cast<faiss::IndexPreTransform*>(transform),
                         const_cast<faiss::IndexHNSW*>(hnsw));
}

inline std::tuple<const faiss::IndexIDMap*, const faiss::IndexPreTransform*,
                  const faiss::IndexHNSW*>
UnpackHnsw(const faiss::Index* index) {
  return CheckAndUnpackHnsw(index, nullptr);
}

inline std::tuple<faiss::IndexIDMap*, faiss::IndexPreTransform*, faiss::IndexHNSW*>
UnpackHnswMutable(faiss::Index* index) {
  auto [id_map, transform, hnsw] = UnpackHnsw(index);
  return std::make_tuple(const_cast<faiss::IndexIDMap*>(id_map),
                         const_cast<faiss::IndexPreTransform*>(transform),
                         const_cast<faiss::IndexHNSW*>(hnsw));
}

/************************************************************
 * Faiss IVF-PQ index
 ************************************************************/

inline std::string GetIvfPqRepr(const VectorIndexCommonParams& common_params,
                                const FaissIvfPqIndexParams& index_params) {
  std::ostringstream oss;

  if (common_params.metric_type == MetricType::kCosineSimilarity &&
      !common_params.is_vector_normed) {
    oss << "L2Norm,";
  }
  oss << "IVF" << index_params.nlist << ",";
  oss << "PQ" << index_params.M << "x" << index_params.nbits;

  return oss.str();
}

inline std::tuple<const faiss::IndexPreTransform*, const tenann::IndexIvfPq*> CheckAndUnpackIvfPq(
    const faiss::Index* index, const VectorIndexCommonParams* common_params) {
  const faiss::Index* sub_index = index;
  const faiss::IndexPreTransform* transform = nullptr;

  // If [common_params] is provided, the [index] should be consistent with it. For example, if
  // `common_params->metric_type == MetricType::kCosineSimilarity` and
  // `!common_params->is_vector_normed` are satisfied, the [index] must be of type
  // `faiss::IndexPreTransform`.
  if (common_params != nullptr && common_params->metric_type == MetricType::kCosineSimilarity &&
      !common_params->is_vector_normed) {
    transform = CHECKED_FAISS_DOWN_CAST(faiss::IndexPreTransform, sub_index);
    sub_index = transform->index;
  } else if (transform = dynamic_cast<const faiss::IndexPreTransform*>(sub_index)) {
    T_LOG(DEBUG) << " Parse Index as faiss::IndexPreTransform.";
    sub_index = transform->index;
  }

  auto ivfpq = CHECKED_FAISS_DOWN_CAST(tenann::IndexIvfPq, sub_index);

  return std::make_tuple(transform, ivfpq);
}

inline std::tuple<faiss::IndexPreTransform*, tenann::IndexIvfPq*> CheckAndUnpackIvfPqMutable(
    faiss::Index* index, const VectorIndexCommonParams* common_params) {
  auto [transform, ivfpq] = CheckAndUnpackIvfPq(index, common_params);
  return std::make_tuple(const_cast<faiss::IndexPreTransform*>(transform),
                         const_cast<tenann::IndexIvfPq*>(ivfpq));
}

inline std::tuple<const faiss::IndexPreTransform*, const tenann::IndexIvfPq*> UnpackIvfPq(
    const faiss::Index* index) {
  return CheckAndUnpackIvfPq(index, nullptr);
}

inline std::tuple<faiss::IndexPreTransform*, tenann::IndexIvfPq*> UnpackIvfPqMutable(
    faiss::Index* index) {
  auto [transform, ivfpq] = UnpackIvfPq(index);
  return std::make_tuple(const_cast<faiss::IndexPreTransform*>(transform),
                         const_cast<tenann::IndexIvfPq*>(ivfpq));
}

/************************************************************
 * Faiss IVF-SQ index
 ************************************************************/

inline std::tuple<const faiss::IndexPreTransform*, const faiss::IndexIVFScalarQuantizer*>
CheckAndUnpackIvfSq(const faiss::Index* index, const VectorIndexCommonParams* common_params) {
  const faiss::Index* sub_index = index;
  const faiss::IndexPreTransform* transform = nullptr;

  if (common_params != nullptr && common_params->metric_type == MetricType::kCosineSimilarity &&
      !common_params->is_vector_normed) {
    transform = CHECKED_FAISS_DOWN_CAST(faiss::IndexPreTransform, sub_index);
    sub_index = transform->index;
  } else if (transform = dynamic_cast<const faiss::IndexPreTransform*>(sub_index)) {
    T_LOG(DEBUG) << " Parse Index as faiss::IndexPreTransform.";
    sub_index = transform->index;
  }

  auto ivf_sq = CHECKED_FAISS_DOWN_CAST(faiss::IndexIVFScalarQuantizer, sub_index);
  return std::make_tuple(transform, ivf_sq);
}

inline std::tuple<faiss::IndexPreTransform*, faiss::IndexIVFScalarQuantizer*>
CheckAndUnpackIvfSqMutable(faiss::Index* index, const VectorIndexCommonParams* common_params) {
  auto [transform, ivf_sq] = CheckAndUnpackIvfSq(index, common_params);
  return std::make_tuple(const_cast<faiss::IndexPreTransform*>(transform),
                         const_cast<faiss::IndexIVFScalarQuantizer*>(ivf_sq));
}

inline std::tuple<const faiss::IndexPreTransform*, const faiss::IndexIVFScalarQuantizer*>
UnpackIvfSq(const faiss::Index* index) {
  return CheckAndUnpackIvfSq(index, nullptr);
}

inline std::tuple<faiss::IndexPreTransform*, faiss::IndexIVFScalarQuantizer*> UnpackIvfSqMutable(
    faiss::Index* index) {
  auto [transform, ivf_sq] = UnpackIvfSq(index);
  return std::make_tuple(const_cast<faiss::IndexPreTransform*>(transform),
                         const_cast<faiss::IndexIVFScalarQuantizer*>(ivf_sq));
}

/// An IVF-RaBitQ index is always an IndexPreTransform (it holds the rotation) over an
/// IndexIVFRaBitQ.
inline std::tuple<const faiss::IndexPreTransform*, const faiss::IndexIVFRaBitQ*>
CheckAndUnpackIvfRaBitQ(const faiss::Index* index) {
  auto transform = CHECKED_FAISS_DOWN_CAST(faiss::IndexPreTransform, index);
  auto ivf = CHECKED_FAISS_DOWN_CAST(faiss::IndexIVFRaBitQ, transform->index);
  // The list-by-list reader does not make the checks of faiss' own.
  int d = transform->d;
  for (const auto* vt : transform->chain) {
    T_CHECK_EQ(vt->d_in, d) << "the transforms of the IVF-RaBitQ index do not fit together";
    d = vt->d_out;
  }
  T_CHECK_EQ(ivf->d, d) << "the IVF-RaBitQ index is of another dimension than its transforms";
  T_CHECK_NOTNULL(ivf->quantizer);
  T_CHECK_EQ(ivf->quantizer->d, ivf->d);
  if (ivf->is_trained) {
    T_CHECK_EQ(ivf->quantizer->ntotal, static_cast<int64_t>(ivf->nlist));
  }
  T_CHECK_NOTNULL(ivf->invlists);
  rabitq::CheckQuantizer(ivf->rabitq, ivf->d, ivf->metric_type);
  T_CHECK_EQ(ivf->code_size, ivf->rabitq.code_size);
  return std::make_tuple(transform, ivf);
}

}  // namespace faiss_util

}  // namespace tenann
