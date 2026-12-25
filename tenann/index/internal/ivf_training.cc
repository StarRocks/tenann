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

#include "faiss/IndexIVF.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/impl/FaissException.h"
#include "tenann/common/logging.h"

namespace tenann {

namespace {

// IndexIVF::train leaves such a quantizer as it is.
bool HasCentroids(const faiss::IndexIVF& ivf) {
  return ivf.quantizer->is_trained && static_cast<size_t>(ivf.quantizer->ntotal) == ivf.nlist;
}

CentroidTrainingStats TrainCentroids(faiss::IndexIVF* ivf, faiss::idx_t n, const float* x) {
  CentroidTrainingStats stats;
  if (HasCentroids(*ivf)) return stats;
  const auto start = std::chrono::steady_clock::now();
  // faiss k-means, the first step of IndexIVF::train.
  ivf->train_q1(n, x, ivf->verbose, ivf->metric_type);
  stats.trainer = CentroidTrainer::kKMeans;
  stats.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return stats;
}

}  // namespace

CentroidTrainingStats TrainIvfIndex(faiss::Index* index, faiss::idx_t n, const float* x) {
  auto* transform = dynamic_cast<faiss::IndexPreTransform*>(index);
  auto* ivf = dynamic_cast<faiss::IndexIVF*>(transform != nullptr ? transform->index : index);
  T_CHECK(ivf != nullptr) << "not an IVF index";
  // The rows as the IVF index sees them; the builders' transform, a normalization, is not trained.
  const faiss::TransformedVectors rows(x, transform != nullptr ? transform->apply_chain(n, x) : x);
  const CentroidTrainingStats stats = TrainCentroids(ivf, n, rows.x);
  // The centroids are there, so this trains the encoder only.
  ivf->train(n, rows.x);
  if (transform != nullptr) transform->is_trained = true;
  return stats;
}

}  // namespace tenann
