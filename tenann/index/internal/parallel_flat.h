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

#include "faiss/IndexFlat.h"

namespace tenann {

// An IndexFlat whose search of many queries is split over the OpenMP threads, each searching its own
// rows. faiss's flat search runs on BLAS, which TenANN links single-threaded, so the k-means
// assignment of IVF training and the assignment of rows added to an IVF index would otherwise run on
// one core. The results are the same as IndexFlat's, and the index is written as a plain IndexFlat.
struct ParallelSearchFlat : faiss::IndexFlat {
  using faiss::IndexFlat::IndexFlat;

  void search(faiss::idx_t n, const float* x, faiss::idx_t k, float* distances, faiss::idx_t* labels,
              const faiss::SearchParameters* params = nullptr) const override;
};

}  // namespace tenann
