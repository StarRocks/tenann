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
#include <exception>

#include "faiss/utils/distances.h"

namespace tenann {

// faiss's BLAS search computes the distances of distance_compute_blas_query_bs queries at a time, from the
// first query on, and BLAS may round a block differently depending on how many rows it has. So each thread
// takes whole blocks, the last one also the rows after them, and every block it computes is the block faiss
// computes without the split: the results are the same to the bit on any CPU and for any thread count. A
// share is also kept above faiss's BLAS threshold, so it takes the same path as the whole search.
void ParallelSearchFlat::search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances,
                                faiss::idx_t* labels, const faiss::SearchParameters* params) const {
  const faiss::idx_t block = std::max(1, faiss::distance_compute_blas_query_bs);
  const faiss::idx_t blas_rows = (std::max(0, faiss::distance_compute_blas_threshold) + d - 1) / d;
  const faiss::idx_t min_blocks = std::max<faiss::idx_t>(1, (blas_rows + block - 1) / block);
  const faiss::idx_t blocks = n / block;
  const int threads =
      omp_in_parallel() ? 1 : static_cast<int>(std::min<faiss::idx_t>(omp_get_max_threads(), blocks / min_blocks));
  if (threads <= 1) {
    faiss::IndexFlat::search(n, x, k, distances, labels, params);
    return;
  }
  // An exception must not leave the parallel region: that ends the process. The first one is rethrown after it.
  std::exception_ptr error;
#pragma omp parallel for num_threads(threads) schedule(static, 1)
  for (int t = 0; t < threads; t++) {
    const faiss::idx_t i0 = blocks * t / threads * block;
    const faiss::idx_t i1 = t == threads - 1 ? n : blocks * (t + 1) / threads * block;
    try {
      faiss::IndexFlat::search(i1 - i0, x + i0 * d, k, distances + i0 * k, labels + i0 * k, params);
    } catch (...) {
#pragma omp critical(tenann_parallel_flat_error)
      if (error == nullptr) error = std::current_exception();
    }
  }
  if (error != nullptr) std::rethrow_exception(error);
}

}  // namespace tenann
