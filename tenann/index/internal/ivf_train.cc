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

#include "tenann/index/internal/ivf_train.h"

#include <omp.h>

#include <memory>

#include "faiss/IndexFlat.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/SuperKMeans.h"
#include "tenann/common/logging.h"

namespace tenann {

namespace {

// Where faiss documents SuperKMeans to work (it rejects d < 32 outright).
constexpr int kMinDim = 128;
// Below these, SuperKMeans is no faster than Lloyd: its pruning pays off with many centroids, and it
// needs OpenMP threads, while Lloyd's time goes to a single-threaded BLAS.
constexpr size_t kMinNlist = 1024;
constexpr int kMinThreads = 4;

}  // namespace

bool UseSuperKMeans(const faiss::IndexIVF& ivf, faiss::idx_t n, int threads, bool rows_are_scratch) {
  // SuperKMeans clusters in L2 only; spherical (inner product) training stays on Lloyd.
  if (ivf.metric_type != faiss::METRIC_L2 || ivf.cp.spherical) return false;
  // Only the default path of IndexIVF::train: it clusters into an empty flat quantizer.
  if (ivf.quantizer_trains_alone != 0 || ivf.clustering_index != nullptr) return false;
  if (dynamic_cast<const faiss::IndexFlat*>(ivf.quantizer) == nullptr || ivf.quantizer->ntotal != 0) {
    return false;
  }
  // Both subsample to max_points_per_centroid rows per centroid and copy the sample. Short of that,
  // SuperKMeans needs a rotated copy of all the rows where Lloyd reads them as they are, unless it
  // may rotate them in place.
  const bool subsampled =
      static_cast<size_t>(n) > ivf.nlist * static_cast<size_t>(ivf.cp.max_points_per_centroid);
  if (!subsampled && !rows_are_scratch) return false;
  return ivf.d >= kMinDim && ivf.nlist >= kMinNlist && n >= static_cast<faiss::idx_t>(ivf.nlist) &&
         threads >= kMinThreads;
}

bool TrainIvfCentroidsWithSuperKMeans(faiss::Index* index, faiss::idx_t n, const float* x) {
  auto* transform = dynamic_cast<faiss::IndexPreTransform*>(index);
  auto* ivf = dynamic_cast<faiss::IndexIVF*>(transform != nullptr ? transform->index : index);
  // Cosine on raw rows: the IVF index is trained on normalized rows. The copy normalized here is
  // ours, so SuperKMeans may rotate it in place.
  const bool normalize = transform != nullptr && !transform->chain.empty();
  if (ivf == nullptr || !UseSuperKMeans(*ivf, n, omp_get_max_threads(), normalize)) return false;

  faiss::SuperKMeansParameters params;
  static_cast<faiss::ClusteringParameters&>(params) = ivf->cp;
  faiss::SuperKMeans kmeans(static_cast<int>(ivf->d), static_cast<int>(ivf->nlist), params);
  if (normalize) {
    // apply_chain returns a new[] buffer when the chain is not empty.
    std::unique_ptr<float[]> normalized(const_cast<float*>(transform->apply_chain(n, x)));
    kmeans.train_in_place(n, normalized.get());
  } else {
    kmeans.train(n, x);
  }

  ivf->quantizer->reset();
  ivf->quantizer->add(ivf->nlist, kmeans.centroids.data());
  VLOG(VERBOSE_DEBUG) << "trained " << ivf->nlist << " IVF centroids on " << n
                      << " rows with SuperKMeans";
  return true;
}

}  // namespace tenann
