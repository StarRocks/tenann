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

#include "tenann/builder/faiss_ivf_rabitq_index_builder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "faiss/Clustering.h"
#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/VectorTransform.h"
#include "faiss/utils/distances.h"
#include "faiss/utils/random.h"
#include "tenann/common/logging.h"
#include "tenann/index/index.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/ivf_training.h"
#include "tenann/index/internal/metric_util.h"
#include "tenann/index/internal/parallel_flat.h"
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/util/runtime_profile_macros.h"

namespace tenann {

namespace {

// The factor that brings unit centroids near their rows: the mean inner product of a row and its
// centroid, over an even selection of the n rows, in which a very long row counts only as one of
// LongRowLimit. One factor for all centroids changes neither the list a row goes to nor the lists a
// query probes, as both compare inner products.
float CentroidScale(size_t dim, const std::vector<float>& centroids, size_t n, const float* x) {
  constexpr size_t kMaxRows = 4096;
  const size_t m = std::min(n, kMaxRows);
  std::vector<float> rows(m * dim);
  for (size_t i = 0; i < m; i++) std::copy_n(x + i * n / m * dim, dim, rows.data() + i * dim);
  std::vector<float> products(m);
  std::vector<faiss::idx_t> labels(m);
  ParallelSearchFlat index(dim, faiss::METRIC_INNER_PRODUCT);
  index.add(centroids.size() / dim, centroids.data());
  index.search(m, rows.data(), 1, products.data(), labels.data());
  // The centroids have unit length: no product is above its row's length.
  const double limit = rabitq::LongRowLimit(m, dim, rows.data());
  double sum = 0;
  for (float product : products) sum += std::min<double>(product, limit);
  const auto mean = static_cast<float>(sum / m);
  // Rows that are all zero, or point away from every centroid, leave the centroids as they are.
  return std::isfinite(mean) && mean > 0 ? mean : 1.0f;
}

}  // namespace

FaissIvfRaBitQIndexBuilder::FaissIvfRaBitQIndexBuilder(const IndexMeta& meta)
    : FaissIndexBuilderWithBuffer(meta) {
  FetchParameters(meta, &index_params_);
  FetchParameters(meta, &search_params_);
}

FaissIvfRaBitQIndexBuilder::~FaissIvfRaBitQIndexBuilder() = default;

IndexRef FaissIvfRaBitQIndexBuilder::InitIndex() {
  try {
    const auto faiss_metric = ToFaissMetric(physical_metric_);
    auto rotation = rabitq::MakeRotation(common_params_.dim);
    const int d_out = rotation->d_out;

    auto quantizer = std::make_unique<ParallelSearchFlat>(d_out, faiss_metric);
    auto ivf = std::make_unique<faiss::IndexIVFRaBitQ>(
        quantizer.get(), d_out, index_params_.nlist, faiss_metric, /*own_invlists=*/true,
        static_cast<uint8_t>(index_params_.rabitq_nbits));
    quantizer.release();
    ivf->own_fields = true;
    ivf->qb = kRaBitQQueryBits;
    ivf->nprobe = search_params_.nprobe;
    ivf->max_codes = search_params_.max_codes;
    // As faiss' index_factory sets an IVF up, and as IVF-PQ and IVF-SQ do.
    ivf->quantizer_trains_alone = 0;
    ivf->cp.spherical = physical_metric_ == MetricType::kInnerProduct;

    auto index_pt = std::make_unique<faiss::IndexPreTransform>(rotation.get(), ivf.get());
    rotation.release();
    ivf.release();
    index_pt->own_fields = true;
    if (common_params_.metric_type == MetricType::kCosineSimilarity &&
        !common_params_.is_vector_normed) {
      index_pt->prepend_transform(
          std::make_unique<faiss::NormalizationTransform>(common_params_.dim, 2.0).release());
    }
    return std::make_shared<Index>(index_pt.release(), IndexType::kFaissIvfRaBitQ,
                                   [](void* index) { delete static_cast<faiss::Index*>(index); });
  }
  CATCH_FAISS_ERROR
  CATCH_JSON_ERROR
}

IndexBuilder& FaissIvfRaBitQIndexBuilder::Flush() {
  try {
    T_SCOPED_TIMER(flush_total_timer_);
    T_LOG_IF(ERROR, !is_opened_) << "index builder has not been opened";
    T_LOG_IF(ERROR, index_ref_ == nullptr) << "index has not been built";

    const idx_t dim = common_params_.dim;
    const idx_t* ids = !id_buffer_.empty() ? id_buffer_.data() : row_id_;
    const float* x = nullptr;
    idx_t n = 0;
    if (!data_buffer_.empty()) {
      x = data_buffer_.data();
      n = data_buffer_.size() / dim;
    } else if (input_row_iterator_) {
      x = input_row_iterator_->data();
      n = input_row_iterator_->size();
    }

    auto* index = GetFaissIndex();
    if (!index->is_trained && n > 0) TrainCoarseQuantizer(n, x);
    // In batches: the transform chain makes a rotated copy of what it is given, with the padded
    // dimension.
    for (idx_t first = 0; first < n; first += rabitq::kEncodeBatchRows) {
      const idx_t rows = std::min<idx_t>(rabitq::kEncodeBatchRows, n - first);
      if (ids != nullptr) {
        index->add_with_ids(rows, x + first * dim, ids + first);
      } else {
        index->add(rows, x + first * dim);
      }
    }

    data_buffer_.clear();
    data_buffer_.shrink_to_fit();
    id_buffer_.clear();
    id_buffer_.shrink_to_fit();
    input_row_iterator_.reset();
    row_id_ = nullptr;

    index_writer_->WriteIndex(index_ref_, index_save_path_, memory_only_);
  }
  CATCH_FAISS_ERROR;

  return *this;
}

void FaissIvfRaBitQIndexBuilder::TrainCoarseQuantizer(idx_t n, const float* x) {
  auto* index_pt = static_cast<faiss::IndexPreTransform*>(GetFaissIndex());
  auto* ivf = dynamic_cast<faiss::IndexIVFRaBitQ*>(index_pt->index);
  T_CHECK_NOTNULL(ivf);
  const auto* rotation = dynamic_cast<const faiss::BlockHadamardRotation*>(index_pt->chain.back());
  T_CHECK_NOTNULL(rotation);
  const bool normalize = index_pt->chain.size() > 1;
  const size_t dim = common_params_.dim;
  const size_t nlist = ivf->nlist;

  // The rows the centroids are trained on: the finite ones, at most max_points_per_centroid per
  // list, picked at random as faiss' Clustering would, so only the sample is ever copied.
  std::vector<idx_t> rows;
  rows.reserve(n);
  for (idx_t i = 0; i < n; i++) {
    if (rabitq::IsFiniteRow(x + i * dim, dim)) rows.push_back(i);
  }
  const size_t max_rows = static_cast<size_t>(ivf->cp.max_points_per_centroid) * nlist;
  if (rows.size() > max_rows) {
    std::vector<int> perm(rows.size());
    faiss::rand_perm(perm.data(), perm.size(), ivf->cp.seed);
    std::vector<idx_t> picked(max_rows);
    for (size_t i = 0; i < max_rows; i++) picked[i] = rows[perm[i]];
    std::sort(picked.begin(), picked.end());
    rows.swap(picked);
  }
  std::vector<float> sample(rows.size() * dim);
  for (size_t i = 0; i < rows.size(); i++) {
    std::copy_n(x + rows[i] * dim, dim, sample.data() + i * dim);
  }
  if (normalize) faiss::fvec_renorm_L2(dim, rows.size(), sample.data());

  // Trained in the original space: a rotation keeps every distance, so the lists are the same as in
  // the rotated space, without the padded dimensions. With e-means if the writer options ask for it
  // and it can run, else with k-means, set up as IndexIVF::train_q1 would.
  const auto start = std::chrono::steady_clock::now();
  const bool cosine = common_params_.metric_type == MetricType::kCosineSimilarity;
  const int epochs = index_writer_options_.emeans_epochs;
  std::vector<float> centroids;
  if (epochs > 0 && TrainEmeansCentroids(dim, nlist, rows.size(), sample.data(), epochs, cosine,
                                         ivf->cp, &centroids)) {
    centroid_training_stats_.trainer = CentroidTrainer::kEMeans;
  } else {
    ParallelSearchFlat assigner(dim, ivf->metric_type);
    faiss::Clustering clustering(dim, nlist, ivf->cp);
    clustering.train(rows.size(), sample.data(), assigner);
    centroids.swap(clustering.centroids);
    centroid_training_stats_.trainer = CentroidTrainer::kKMeans;
  }
  centroid_training_stats_.seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  if (ivf->cp.spherical) {
    // The centroids have unit length, the rows any. A code holds a row's difference to its
    // centroid, which has to be small for the code to tell rows apart.
    const float scale = CentroidScale(dim, centroids, rows.size(), sample.data());
    for (float& v : centroids) v *= scale;
  }
  std::vector<float>().swap(sample);

  std::vector<float> rotated(nlist * rotation->d_out);
  rotation->apply_noalloc(nlist, centroids.data(), rotated.data());
  ivf->quantizer->reset();
  ivf->quantizer->add(nlist, rotated.data());
  ivf->quantizer->is_trained = true;
  ivf->is_trained = true;
  index_pt->is_trained = true;
}

}  // namespace tenann
