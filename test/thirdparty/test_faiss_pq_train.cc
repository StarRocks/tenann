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

#include <omp.h>

#include <random>
#include <vector>

#include "faiss/impl/ProductQuantizer.h"
#include "gtest/gtest.h"

// The faiss patch trains the PQ sub-quantizers on separate threads. Each one is still trained alone, on
// the same rows with the same seed, so the codebook must not depend on the thread count.
TEST(FaissPqTrainTest, CodebookIndependentOfThreadCount) {
  const size_t d = 64, M = 16, n = 256 * 40;
  std::mt19937 rng(123);
  std::normal_distribution<float> dist;
  std::vector<float> x(n * d);
  for (auto& v : x) v = dist(rng);

  const int saved = omp_get_max_threads();
  std::vector<std::vector<float>> codebooks;
  for (int threads : {1, 4, 8}) {
    omp_set_num_threads(threads);
    faiss::ProductQuantizer pq(d, M, 8);
    pq.train(n, x.data());
    codebooks.push_back(pq.centroids);
  }
  omp_set_num_threads(saved);

  EXPECT_EQ(codebooks[0], codebooks[1]);
  EXPECT_EQ(codebooks[0], codebooks[2]);
}
