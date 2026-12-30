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

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <tuple>
#include <utility>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/VectorTransform.h"
#include "faiss/clone_index.h"
#include "faiss/impl/FaissException.h"
#include "faiss/impl/io.h"
#include "faiss/index_io.h"
#include "gtest/gtest.h"
#include "tenann/index/internal/rabitq_util.h"

namespace tenann {

namespace {

std::vector<float> RandomRows(int n, int dim) {
  std::mt19937 rng(dim);
  std::normal_distribution<float> normal;
  std::vector<float> x(static_cast<size_t>(n) * dim);
  for (auto& v : x) v = normal(rng);
  return x;
}

double Dot(const float* a, const float* b, int dim) {
  return std::inner_product(a, a + dim, b, 0.0, std::plus<>(),
                            [](double p, double q) { return p * q; });
}

}  // namespace

TEST(RaBitQRotationTest, CodesOfMoreBitsArePaddedLess) {
  for (auto [dim, one_bit, more_bits] : std::vector<std::tuple<int, int, int>>{
           {1, 128, 64}, {100, 128, 128}, {384, 512, 384}, {768, 768, 768}, {960, 1024, 960}}) {
    EXPECT_EQ(rabitq::MakeRotation(dim, 1)->d_out, one_bit);
    for (int bits : {2, 4, 8}) EXPECT_EQ(rabitq::MakeRotation(dim, bits)->d_out, more_bits);
  }
}

TEST(RaBitQRotationTest, InnerProductsAreKeptInAnyDimension) {
  constexpr int kRows = 20;
  for (auto [dim, bits, padded] : std::vector<std::tuple<int, int, int>>{{1, 1, 128},
                                                                         {100, 1, 128},
                                                                         {128, 1, 128},
                                                                         {129, 1, 256},
                                                                         {384, 1, 512},
                                                                         {768, 1, 768},
                                                                         {960, 1, 1024},
                                                                         {1536, 1, 1536},
                                                                         {1, 4, 64},
                                                                         {129, 4, 192},
                                                                         {300, 4, 320},
                                                                         {384, 4, 384},
                                                                         {960, 4, 960}}) {
    auto rotation = rabitq::MakeRotation(dim, bits);
    ASSERT_EQ(rotation->d_in, dim);
    ASSERT_EQ(rotation->d_out, padded);
    const auto x = RandomRows(kRows, dim);
    std::vector<float> y(static_cast<size_t>(kRows) * padded);
    rotation->apply_noalloc(kRows, x.data(), y.data());
    for (int i = 0; i < kRows; i++) {
      for (int j = 0; j <= i; j++) {
        const double before = Dot(&x[i * dim], &x[j * dim], dim);
        EXPECT_NEAR(Dot(&y[i * padded], &y[j * padded], padded), before, 1e-5 * (dim + 1))
            << dim << " " << i << " " << j;
      }
      // A row rotates alone as it does among others.
      std::vector<float> one(padded);
      rotation->apply_noalloc(1, &x[i * dim], one.data());
      EXPECT_EQ(std::memcmp(one.data(), &y[i * padded], padded * sizeof(float)), 0) << dim;
    }
  }
}

// What a single coordinate holds ends up all over the vector, in every block, wherever it was: rows
// that vary in a few coordinates only need this for one bit per dimension to tell them apart.
TEST(RaBitQRotationTest, EveryCoordinateSpreadsOverAllBlocks) {
  for (int dim : {768, 1536}) {  // each a block of two thirds and one of a third
    auto rotation = rabitq::MakeRotation(dim, 1);
    std::vector<float> x(dim), y(dim);
    for (int i = 0; i < dim; i++) {
      x[i] = 1;
      rotation->apply_noalloc(1, x.data(), y.data());
      x[i] = 0;
      const double first_block = Dot(y.data(), y.data(), dim / 3 * 2);
      EXPECT_GT(first_block, 0.4) << dim << " " << i;
      EXPECT_LT(first_block, 0.9) << dim << " " << i;
      for (float v : y) ASSERT_LT(std::abs(v), 8 / std::sqrt(dim)) << dim << " " << i;
    }
  }
}

// The file keeps the seed alone, so what is made of it can't change: the codes of existing files
// would no longer match their queries.
TEST(RaBitQRotationTest, TheRotationOfASeedNeverChanges) {
  struct Case {
    int dim, padded;  // two blocks, three, and a padding only a file can have
    std::vector<std::pair<int, float>> expected;
  };
  for (const Case& c : std::vector<Case>{{600,
                                          768,
                                          {{0, -419.6237f},
                                           {1, 205.5775f},
                                           {511, 539.4125f},
                                           {512, 342.8829f},
                                           {767, -511.3499f}}},
                                         {1700,
                                          1792,
                                          {{0, 1792.2004f},
                                           {1, -1307.3241f},
                                           {1023, 1203.6821f},
                                           {1024, -393.1217f},
                                           {1791, -820.8754f}}},
                                         {600,
                                          640,
                                          {{0, 314.5170f},
                                           {1, 130.6137f},
                                           {511, 616.0894f},
                                           {512, 49.8942f},
                                           {639, -119.7845f}}}}) {
    std::vector<float> x(c.dim), y(c.padded);
    std::iota(x.begin(), x.end(), 1.0f);
    faiss::BlockHadamardRotation(c.dim, c.padded, rabitq::kRotationSeed)
        .apply_noalloc(1, x.data(), y.data());
    for (auto [i, v] : c.expected) EXPECT_NEAR(y[i], v, 1e-1) << c.padded << " " << i;
  }
}

TEST(RaBitQRotationTest, SurvivesTheFileAndCloning) {
  const int dim = 600;
  auto rotation = rabitq::MakeRotation(dim, 1);
  const int padded = rotation->d_out;
  const auto x = RandomRows(1, dim);
  std::vector<float> expected(padded);
  rotation->apply_noalloc(1, x.data(), expected.data());

  faiss::IndexPreTransform index(rotation.release(), new faiss::IndexFlatL2(padded));
  index.own_fields = true;
  faiss::VectorIOWriter writer;
  faiss::write_index(&index, &writer);
  faiss::VectorIOReader reader;
  reader.data = writer.data;
  std::unique_ptr<faiss::Index> read(faiss::read_index(&reader));
  std::unique_ptr<faiss::Index> cloned(faiss::clone_index(&index));
  for (const auto* copy : {read.get(), cloned.get()}) {
    const auto* pt = dynamic_cast<const faiss::IndexPreTransform*>(copy);
    ASSERT_NE(pt, nullptr);
    std::unique_ptr<const float[]> y(pt->apply_chain(1, x.data()));
    EXPECT_EQ(std::memcmp(y.get(), expected.data(), padded * sizeof(float)), 0);
  }

  // The rotation's fourcc, seed, input and output dimensions.
  const char fourcc[] = "HRbl";
  auto at = std::search(writer.data.begin(), writer.data.end(), fourcc, fourcc + 4);
  ASSERT_NE(at, writer.data.end());
  // Too few, no multiple of 64, too many, and not those of the index inside.
  for (int wrong : {-256, 0, 512, 767, 1216, 1024, 640}) {
    faiss::VectorIOReader corrupt;
    corrupt.data = writer.data;
    std::memcpy(corrupt.data.data() + (at - writer.data.begin()) + 12, &wrong, sizeof(wrong));
    EXPECT_THROW(delete faiss::read_index(&corrupt), faiss::FaissException) << wrong;
  }
}

TEST(RaBitQRotationTest, MeanSkipsNonFiniteRows) {
  std::vector<float> rows = {1, 2, NAN, 0, 3, 4, std::numeric_limits<float>::infinity(), 1};
  std::vector<float> mean;
  EXPECT_EQ(rabitq::FiniteMean(4, 2, rows.data(), &mean), 2u);
  EXPECT_FLOAT_EQ(mean[0], 2.0f);
  EXPECT_FLOAT_EQ(mean[1], 3.0f);
  // A row far longer than the others counts as one of four times their length.
  std::vector<float> uneven(2 * 100, 1.0f);
  uneven[0] = 3e6f, uneven[1] = -4e6f;
  EXPECT_EQ(rabitq::FiniteMean(100, 2, uneven.data(), &mean), 100u);
  const double limit = 4 * std::sqrt(2.0);
  EXPECT_NEAR(mean[0], (99 + 0.6 * limit) / 100, 1e-5);
  EXPECT_NEAR(mean[1], (99 - 0.8 * limit) / 100, 1e-5);
  // The limit does not depend on the order of the rows, nor on how many are zero.
  constexpr int kMany = 8192;
  std::vector<float> mixed(2 * kMany, 0.0f);
  for (int first : {0, 1}) {
    for (float small : {0.0f, 0.01f}) {
      for (int i = 0; i < kMany; i++) mixed[2 * i] = i % 2 == first ? 1.0f : small;
      EXPECT_FLOAT_EQ(rabitq::LongRowLimit(kMany, 2, mixed.data()), 4.0f) << first << " " << small;
    }
  }
  EXPECT_TRUE(std::isinf(rabitq::LongRowLimit(1, 2, std::vector<float>(2, 0.0f).data())));
  EXPECT_EQ(rabitq::FiniteMean(0, 2, rows.data(), &mean), 0u);
  EXPECT_EQ(mean, std::vector<float>(2, 0.0f));
}

}  // namespace tenann
