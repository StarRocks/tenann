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

#include "tenann/index/internal/parallel_flat.h"

#include <omp.h>

#include <algorithm>

namespace tenann {

namespace {
// faiss's BLAS search takes the queries 4096 at a time; fewer per thread is not worth a split.
constexpr faiss::idx_t kMinRowsPerThread = 4096;
}  // namespace

void ParallelSearchFlat::search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
                                faiss::idx_t* labels, const faiss::SearchParameters* params) const {
  const int threads =
      omp_in_parallel()
          ? 1
          : static_cast<int>(std::min<faiss::idx_t>(omp_get_max_threads(), n / kMinRowsPerThread));
  if (threads <= 1) {
    faiss::IndexFlat::search(n, x, k, distances, labels, params);
    return;
  }
  const faiss::idx_t per = (n + threads - 1) / threads;
#pragma omp parallel for num_threads(threads) schedule(static, 1)
  for (int t = 0; t < threads; t++) {
    const faiss::idx_t i0 = t * per, i1 = std::min(n, i0 + per);
    if (i0 < i1) {
      faiss::IndexFlat::search(i1 - i0, x + i0 * d, k, distances + i0 * k, labels + i0 * k, params);
    }
  }
}

}  // namespace tenann
