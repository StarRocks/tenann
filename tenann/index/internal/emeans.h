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

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tenann {

struct EmeansOptions {
  // Passes over the training rows; faiss makes 3.
  int epochs = 3;
  // Assign rows by inner product and keep the centroids at unit length, as spherical k-means does.
  bool spherical = false;
  // Spherical only: return the centroids at unit length. False returns the plain means of their
  // rows, which is what an index that measures L2 distance to its centroids wants.
  bool unit_centroids = true;
  // Above this many rows per centroid, train on a random sample of that many, as faiss does.
  int max_points_per_centroid = 256;
  // Below this many rows per centroid, where faiss k-means warns, e-means does not run: its first
  // revival would find most centroids without a row yet, move them, and leave lists empty.
  int min_points_per_centroid = 39;
  int64_t seed = 1234;
};

// What a run did, for logs and tests.
struct EmeansStats {
  double objective = 0;         // the last pass's sum of distances of the rows to their centroids
  size_t splits = 0;            // times a centroid moved next to another to split it
  size_t last_pass_splits = 0;  // those of the last pass, whose rows are handed over
};

// E-means (arXiv 2611.09501): clusters the n rows of x into k centroids in a few mini-batch passes,
// the same on any thread count. False, with the cause in *reason, when it cannot run on the rows.
// *labels, for tests: the centroid each training row is counted in, when no rows were sampled.
bool TrainEmeans(size_t d, size_t k, size_t n, const float* x, const EmeansOptions& options,
                 std::vector<float>* centroids, std::string* reason, EmeansStats* stats = nullptr,
                 std::vector<int32_t>* labels = nullptr);

}  // namespace tenann
