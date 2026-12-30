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

#include "tenann/index/internal/hnsw_quantizer.h"

#include <limits>
#include <utility>
#include <vector>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexPQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexRaBitQ.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/VectorTransform.h"
#include "faiss/index_factory.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/index/internal/sq8_fold.h"

namespace tenann {

namespace {

class FlatQuantizer final : public HnswQuantizer {
 public:
  using HnswQuantizer::HnswQuantizer;

  HnswCodes Train(std::unique_ptr<faiss::Index>, faiss::idx_t, const float*) const override {
    return {};
  }
};

class SqQuantizer final : public HnswQuantizer {
 public:
  using HnswQuantizer::HnswQuantizer;

  size_t MinTrainRows() const override { return 1; }
  bool BuildsGraphOnCodes() const override { return true; }

  HnswCodes Train(std::unique_ptr<faiss::Index> storage, faiss::idx_t n,
                  const float* rows) const override {
    if (n > 0) {
      storage->train(n, rows);
      // Compare codes through the folded kernels during the graph build too.
      if (faiss::IndexScalarQuantizer* folded =
              MakeFoldedSq(dynamic_cast<faiss::IndexScalarQuantizer*>(storage.get()))) {
        storage.reset(folded);
      }
    }
    return {std::move(storage), nullptr};
  }
};

class PqQuantizer final : public HnswQuantizer {
 public:
  PqQuantizer(const VectorIndexCommonParams& common_params,
              const FaissHnswIndexParams& index_params, faiss::MetricType metric)
      : HnswQuantizer(common_params, index_params, metric) {
    T_CHECK_GE(index_params_.nbits_pq, 4);
    T_CHECK_LE(index_params_.nbits_pq, 16);
    T_CHECK_GT(index_params_.m_pq, 0);
    T_CHECK_EQ(common_params_.dim % index_params_.m_pq, 0)
        << "HNSW+PQ requires dim (" << common_params_.dim << ") to be divisible by m_pq ("
        << index_params_.m_pq << ")";
    faiss_util::EstimateHnswPqSdcBytes(index_params_.m_pq, index_params_.nbits_pq);
  }

  size_t MinTrainRows() const override {
    // faiss' recommendation: at least 100 training rows per centroid; the PQ codebook has
    // 2^nbits_pq centroids.
    T_CHECK_LT(static_cast<size_t>(index_params_.nbits_pq), std::numeric_limits<size_t>::digits);
    T_CHECK_LE(static_cast<size_t>(1) << index_params_.nbits_pq,
               std::numeric_limits<size_t>::max() / 100);
    return (static_cast<size_t>(1) << index_params_.nbits_pq) * 100;
  }

  HnswCodes Train(std::unique_ptr<faiss::Index> storage, faiss::idx_t n,
                  const float* rows) const override {
    if (n > 0) {
      // faiss trains a PQ under an HNSW through the HNSW: it adds the code-to-code table that later
      // inserts compare with. This one only borrows the storage.
      T_CHECK_NOTNULL(dynamic_cast<faiss::IndexPQ*>(storage.get()));
      faiss::IndexHNSWPQ trainer;
      trainer.storage = storage.get();
      trainer.train(n, rows);
    }
    return {std::move(storage), nullptr};
  }
};

// Puts |hnsw| under an L2Norm transform and an IDMap, as faiss' index factory does.
std::unique_ptr<faiss::Index> WrapHnsw(std::unique_ptr<faiss::IndexHNSW> hnsw, bool l2_norm,
                                       bool id_map) {
  std::unique_ptr<faiss::Index> index = std::move(hnsw);
  if (l2_norm) {
    auto norm = std::make_unique<faiss::NormalizationTransform>(index->d);
    auto wrapped = std::make_unique<faiss::IndexPreTransform>(index.get());
    wrapped->own_fields = true;
    index.release();
    wrapped->prepend_transform(norm.get());
    norm.release();
    index = std::move(wrapped);
  }
  if (id_map) {
    auto wrapped = std::make_unique<faiss::IndexIDMap>(index.get());
    wrapped->own_fields = true;
    index.release();
    index = std::move(wrapped);
  }
  return index;
}

// The graph is built on the float rows, whose place the codes then take. Inserting a row compares
// stored rows with each other, and faiss can only estimate the distance of a query to a RaBitQ
// code, not that of two codes. The graph stays right: the codes are those of the rotated rows, and
// a rotation keeps every distance. The float rows never reach the file.
class RaBitQQuantizer final : public HnswQuantizer {
 public:
  using HnswQuantizer::HnswQuantizer;

  bool CanInsertIntoCodes() const override { return false; }

  // A plain IndexHNSW, which faiss has no factory string for. Its storage is made by Train().
  std::unique_ptr<faiss::Index> CreateIndex(bool use_custom_row_id) const override {
    auto hnsw = std::make_unique<faiss::IndexHNSW>(common_params_.dim, index_params_.M, metric_);
    hnsw->own_fields = true;
    return WrapHnsw(std::move(hnsw), faiss_util::HnswNormalizesRows(common_params_),
                    use_custom_row_id);
  }

  // The codes are those of the rotated rows (padded as rabitq::MakeRotation has it) against the mean
  // of the finite ones.
  HnswCodes Train(std::unique_ptr<faiss::Index>, faiss::idx_t n, const float* rows) const override {
    auto rotation = rabitq::MakeRotation(common_params_.dim, index_params_.rabitq_nbits);
    auto storage =
        std::make_unique<faiss::IndexRaBitQ>(rotation->d_out, metric_, index_params_.rabitq_nbits);
    storage->qb = kRaBitQQueryBits;
    // No rows, no mean: the storage stays untrained, as an empty quantized HNSW does.
    storage->is_trained = n > 0;
    if (n > 0) {
      // A rotation is linear, so the mean of the rotated rows is the rotated mean.
      std::vector<float> mean;
      rabitq::FiniteMean(n, common_params_.dim, rows, &mean);
      storage->center.resize(rotation->d_out);
      rotation->apply_noalloc(1, mean.data(), storage->center.data());
    }
    return {std::move(storage), std::move(rotation)};
  }

  void Encode(HnswCodes* codes, faiss::idx_t n, const float* rows) const override {
    auto* storage = static_cast<faiss::IndexRaBitQ*>(codes->storage.get());
    const auto& rotation = static_cast<const faiss::BlockHadamardRotation&>(*codes->transform);
    const size_t code_size = storage->code_size;
    storage->codes.resize(static_cast<size_t>(n) * code_size);
    rabitq::ForEachRotatedBatch(
        rotation, n, rows, [&](size_t first, size_t num_rows, const float* rotated) {
          storage->sa_encode(num_rows, rotated, storage->codes.data() + first * code_size);
        });
    storage->ntotal = n;
  }
};

}  // namespace

std::unique_ptr<HnswQuantizer> HnswQuantizer::Create(const VectorIndexCommonParams& common_params,
                                                     const FaissHnswIndexParams& index_params,
                                                     faiss::MetricType metric) {
  switch (static_cast<ScalarQuantizerType>(index_params.quantizer)) {
    case ScalarQuantizerType::kFlat:
      return std::make_unique<FlatQuantizer>(common_params, index_params, metric);
    case ScalarQuantizerType::kSQ4:
    case ScalarQuantizerType::kSQ8:
      return std::make_unique<SqQuantizer>(common_params, index_params, metric);
    case ScalarQuantizerType::kPQ:
      return std::make_unique<PqQuantizer>(common_params, index_params, metric);
    case ScalarQuantizerType::kRaBitQ:
      return std::make_unique<RaBitQQuantizer>(common_params, index_params, metric);
    default:
      T_CHECK(false) << "invalid HNSW quantizer value: " << index_params.quantizer;
  }
  return nullptr;
}

std::unique_ptr<faiss::Index> HnswQuantizer::CreateIndex(bool use_custom_row_id) const {
  const auto repr = faiss_util::GetHnswRepr(common_params_, index_params_, use_custom_row_id);
  return std::unique_ptr<faiss::Index>(
      faiss::index_factory(common_params_.dim, repr.c_str(), metric_));
}

void HnswQuantizer::Encode(HnswCodes* codes, faiss::idx_t n, const float* rows) const {
  codes->storage->add(n, rows);
}

}  // namespace tenann
