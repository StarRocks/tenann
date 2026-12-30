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

#include "tenann/index/internal/ivf_training.h"

#include <chrono>
#include <string>
#include <vector>

#include "faiss/IndexIVF.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/impl/FaissException.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/emeans.h"

namespace tenann {

namespace {

// IndexIVF::train leaves such a quantizer as it is.
bool HasCentroids(const faiss::IndexIVF& ivf) {
  return ivf.quantizer->is_trained && static_cast<size_t>(ivf.quantizer->ntotal) == ivf.nlist;
}

// Trains the centroids with e-means and puts them in the quantizer. False when e-means cannot run
// on the rows.
bool TrainCentroidsWithEmeans(faiss::IndexIVF* ivf, faiss::idx_t n, const float* x, int epochs,
                              bool cosine) {
  std::vector<float> centroids;
  if (!TrainEmeansCentroids(ivf->d, ivf->nlist, n, x, epochs, cosine, ivf->cp, &centroids)) {
    return false;
  }
  ivf->quantizer->reset();
  ivf->quantizer->add(ivf->nlist, centroids.data());
  ivf->quantizer->is_trained = true;
  return true;
}

CentroidTrainingStats TrainCentroids(faiss::IndexIVF* ivf, faiss::idx_t n, const float* x,
                                     int emeans_epochs, bool cosine) {
  CentroidTrainingStats stats;
  if (HasCentroids(*ivf)) return stats;
  const auto start = std::chrono::steady_clock::now();
  if (emeans_epochs > 0 && TrainCentroidsWithEmeans(ivf, n, x, emeans_epochs, cosine)) {
    stats.trainer = CentroidTrainer::kEMeans;
  } else {
    // faiss k-means, the first step of IndexIVF::train.
    ivf->train_q1(n, x, ivf->verbose, ivf->metric_type);
    stats.trainer = CentroidTrainer::kKMeans;
  }
  stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return stats;
}

}  // namespace

bool TrainEmeansCentroids(size_t d, size_t nlist, faiss::idx_t n, const float* x, int epochs,
                          bool cosine, const faiss::ClusteringParameters& cp,
                          std::vector<float>* centroids) {
  EmeansOptions options;
  options.epochs = epochs;
  // For cosine on the L2 backend too: on unit rows over L2, plain e-means left lists of very
  // unequal sizes. k-means keeps the index's setting.
  options.spherical = cp.spherical || cosine;
  // Inner product needs unit centroids. Over L2 the means of their rows keep the residuals small
  // that the encoder sees; unit-length centroids enlarge them and cost recall.
  options.unit_centroids = cp.spherical;
  options.max_points_per_centroid = cp.max_points_per_centroid;
  options.min_points_per_centroid = cp.min_points_per_centroid;
  options.seed = cp.seed;
  std::string reason;
  EmeansStats stats;
  if (!TrainEmeans(d, nlist, n, x, options, centroids, &reason, &stats)) {
    VLOG(VERBOSE_INFO) << "e-means cannot train " << nlist << " centroids on " << n << " rows ("
                       << reason << "), training them with k-means";
    return false;
  }
  VLOG(VERBOSE_DEBUG) << "e-means trained " << nlist << " centroids on " << n << " rows: objective "
                      << stats.objective << ", " << stats.splits << " splits, "
                      << stats.last_pass_splits << " in the last pass";
  return true;
}

CentroidTrainingStats TrainIvfIndex(faiss::Index* index, faiss::idx_t n, const float* x,
                                    int emeans_epochs, bool cosine) {
  auto* transform = dynamic_cast<faiss::IndexPreTransform*>(index);
  auto* ivf = dynamic_cast<faiss::IndexIVF*>(transform != nullptr ? transform->index : index);
  T_CHECK(ivf != nullptr) << "not an IVF index";
  // The rows as the IVF index sees them; the builders' transform, a normalization, is not trained.
  const faiss::TransformedVectors rows(x, transform != nullptr ? transform->apply_chain(n, x) : x);
  const CentroidTrainingStats stats = TrainCentroids(ivf, n, rows.x, emeans_epochs, cosine);
  // The centroids are there, so this trains the encoder only.
  ivf->train(n, rows.x);
  if (transform != nullptr) transform->is_trained = true;
  return stats;
}

}  // namespace tenann
