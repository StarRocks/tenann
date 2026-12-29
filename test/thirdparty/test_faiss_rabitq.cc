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

// What the faiss patch changes in RaBitQ codes of more than one bit.

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "faiss/impl/RaBitQuantizer.h"
#include "faiss/impl/RaBitQuantizerMultiBit.h"
#include "gtest/gtest.h"

namespace tenann {
namespace {

constexpr size_t kDim = 64;

double CodeCosine(const std::vector<float>& o, double t, int max_code) {
  double dot = 0, sqr = 0;
  for (float v : o) {
    const double level = std::min<int>(t * v, max_code) + 0.5;
    dot += level * v;
    sqr += level * level;
  }
  return dot / std::sqrt(sqr);
}

// The estimate's error is proportional to the tangent of the angle between a row and its code.
double Tangent(double cosine) { return cosine >= 1 ? 0 : std::sqrt(1 / (cosine * cosine) - 1); }

std::vector<float> Row(std::mt19937* rng, size_t d) {
  std::normal_distribution<float> normal;
  std::vector<float> row(d);
  for (float& v : row) v = normal(*rng);
  return row;
}

TEST(FaissRaBitQTest, TheScaleOfACodeIsNearTheBest) {
  std::mt19937 rng(3);
  for (size_t d : {8, 64, 128, 1024}) {
    for (int bits = 2; bits <= 9; bits++) {
      double ours = 0, best = 0;
      for (int i = 0; i < 30; i++) {
        auto o = Row(&rng, d);
        double norm = 0;
        for (float v : o) norm += v * v;
        for (float& v : o) v = std::fabs(v) / std::sqrt(norm);
        const int max_code = (1 << (bits - 1)) - 1;
        const float t = faiss::rabitq_multibit::compute_optimal_scaling_factor(o.data(), d, bits);
        ours += Tangent(CodeCosine(o, t, max_code));
        double dense = 0;
        const double lowest = max_code / *std::max_element(o.begin(), o.end());
        for (double u = 0.9 * lowest; u < 8 * lowest; u *= 1.003) {
          dense = std::max(dense, CodeCosine(o, u, max_code));
        }
        best += Tangent(dense);
      }
      // With few dimensions and many bits the best scales are narrow peaks, which a short search
      // can miss.
      EXPECT_LE(ours, best * (d < 64 ? 1.3 : 1.15)) << "d " << d << ", bits " << bits;
    }
  }
}

// Distances by all bits, for rows of any length and with coordinates equal to the centroid's.
TEST(FaissRaBitQTest, DistancesByAllBitsAreCloseToTheRows) {
  std::mt19937 rng(5);
  for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
    for (int bits : {4, 8}) {
      for (float scale : {1.0f, 1e-6f, 1e-9f}) {
        for (bool zeros : {false, true}) {
          faiss::RaBitQuantizer quantizer(kDim, metric, bits);
          std::vector<uint8_t> code(quantizer.code_size);
          double error = 0, all = 0;
          for (int i = 0; i < 50; i++) {
            auto row = Row(&rng, kDim), query = Row(&rng, kDim);
            for (size_t j = 0; j < kDim; j++) {
              row[j] *= zeros && j % 2 == 0 ? 0 : scale;
              query[j] *= scale;
            }
            quantizer.compute_codes_core(row.data(), code.data(), 1, nullptr);
            for (int query_bits : {0, 4}) {
              std::unique_ptr<faiss::FlatCodesDistanceComputer> dc(
                  quantizer.get_distance_computer(query_bits, nullptr));
              dc->set_query(query.data());
              double exact = 0, size = 0;
              for (size_t j = 0; j < kDim; j++) {
                const double diff = static_cast<double>(query[j]) - row[j];
                exact += metric == faiss::METRIC_L2 ? diff * diff
                                                    : static_cast<double>(query[j]) * row[j];
                size += static_cast<double>(query[j]) * query[j];
              }
              error += std::fabs(dc->distance_to_code(code.data()) - exact);
              all += size;
            }
          }
          EXPECT_LE(error, all * (bits == 4 ? 0.04 : 0.004))
              << metric << " bits " << bits << " scale " << scale << " zeros " << zeros;
        }
      }
    }
  }
}

}  // namespace
}  // namespace tenann
