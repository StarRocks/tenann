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

// Lets a caller compile against releases with and without IndexBuilder::centroid_training_stats().
#define TENANN_HAS_CENTROID_TRAINING_STATS 1

namespace tenann {

/// What trained the coarse centroids of an IVF index.
enum class CentroidTrainer {
  kNone = 0,    // nothing: not an IVF index, not trained yet, or the centroids were already there
  kKMeans = 1,  // faiss k-means
  kEMeans = 2,  // e-means
};

inline const char* CentroidTrainerName(CentroidTrainer trainer) {
  switch (trainer) {
    case CentroidTrainer::kKMeans:
      return "kmeans";
    case CentroidTrainer::kEMeans:
      return "emeans";
    default:
      return "none";
  }
}

/// How an IVF builder trained its coarse centroids, for the caller to log. Set by the Flush() that
/// trains the index, the first one with rows; kNone and 0 before it, and for any other builder.
struct CentroidTrainingStats {
  CentroidTrainer trainer = CentroidTrainer::kNone;
  /// Wall time of training the centroids. When e-means gave way to k-means, it covers both.
  double seconds = 0;
};

}  // namespace tenann
