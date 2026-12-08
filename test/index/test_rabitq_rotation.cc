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

// The rotation RaBitQ codes are computed in, and the helpers the builders encode with.

#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/VectorTransform.h"
#include "gtest/gtest.h"
#include "tenann/index/internal/rabitq_util.h"

namespace tenann {

TEST(RaBitQRotationTest, OneQueryRotatesAsFaissDoesBitForBit) {
  for (int dim : {100, 128, 768}) {
    auto rotation = rabitq::MakeRotation(dim);
    const int p = rotation->d_out;
    EXPECT_EQ(p & (p - 1), 0) << "dim " << dim;
    EXPECT_GE(p, dim);
    std::mt19937 rng(dim);
    std::normal_distribution<float> normal;
    std::vector<float> x(dim), ours(p), theirs(p);
    for (auto& v : x) v = normal(rng);
    rabitq::RotateOne(*rotation, x.data(), ours.data());
    rotation->apply_noalloc(1, x.data(), theirs.data());
    EXPECT_EQ(std::memcmp(ours.data(), theirs.data(), p * sizeof(float)), 0) << "dim " << dim;

    // The whole chain, with the normalization a cosine index puts in front.
    faiss::IndexFlatL2 sink(p);
    faiss::IndexPreTransform chain(rotation.release(), &sink);
    chain.own_fields = false;
    chain.prepend_transform(new faiss::NormalizationTransform(dim, 2.0));
    std::vector<float> scratch;
    const float* ours_chain = rabitq::ApplyChainToOne(chain, x.data(), &scratch);
    std::unique_ptr<const float[]> theirs_chain(chain.apply_chain(1, x.data()));
    EXPECT_EQ(std::memcmp(ours_chain, theirs_chain.get(), p * sizeof(float)), 0) << "dim " << dim;
    for (auto* vt : chain.chain) delete vt;
    chain.chain.clear();
  }
}

TEST(RaBitQRotationTest, MeanSkipsNonFiniteRows) {
  std::vector<float> rows = {1, 2, NAN, 0, 3, 4, std::numeric_limits<float>::infinity(), 1};
  std::vector<float> mean;
  EXPECT_EQ(rabitq::FiniteMean(4, 2, rows.data(), &mean), 2u);
  EXPECT_FLOAT_EQ(mean[0], 2.0f);
  EXPECT_FLOAT_EQ(mean[1], 3.0f);
  EXPECT_EQ(rabitq::FiniteMean(0, 2, rows.data(), &mean), 0u);
  EXPECT_EQ(mean, std::vector<float>(2, 0.0f));
}

}  // namespace tenann
