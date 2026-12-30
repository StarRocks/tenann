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
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexHNSW.h"
#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexRaBitQ.h"
#include "faiss/impl/IDSelector.h"
#include "faiss/impl/RaBitQUtils.h"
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

// The error bound of the estimate by the first bits, without which a row could be passed over.
TEST(FaissRaBitQTest, VeryLongRowsHaveAnErrorBoundAsWell) {
  constexpr size_t kLongDim = 960;
  std::mt19937 rng(7);
  const auto row = Row(&rng, kLongDim);
  float bounds[2];
  const float scales[] = {1.0f, 1e17f};  // the second's squared length is 1e37
  for (int i = 0; i < 2; i++) {
    auto scaled = row;
    for (float& v : scaled) v *= scales[i];
    faiss::RaBitQuantizer quantizer(kLongDim, faiss::METRIC_L2, 4);
    std::vector<uint8_t> code(quantizer.code_size);
    quantizer.compute_codes_core(scaled.data(), code.data(), 1, nullptr);
    faiss::rabitq_utils::SignBitFactorsWithError factors;
    std::memcpy(&factors, code.data() + kLongDim / 8, sizeof(factors));
    bounds[i] = factors.f_error / scales[i];
  }
  EXPECT_GT(bounds[0], 0);
  EXPECT_NEAR(bounds[1] / bounds[0], 1, 1e-3);
}

// The storage of an HNSW that has the distance to every row it meets computed by all bits.
struct AllBitsStorage : faiss::IndexRaBitQ {
  using IndexRaBitQ::IndexRaBitQ;

  struct AllBits : faiss::DistanceComputer {
    std::unique_ptr<faiss::DistanceComputer> rabitq;
    void set_query(const float* x) override { rabitq->set_query(x); }
    float operator()(faiss::idx_t i) override { return (*rabitq)(i); }
    float symmetric_dis(faiss::idx_t, faiss::idx_t) override { return 0; }
  };

  faiss::DistanceComputer* get_distance_computer() const override {
    auto all_bits = std::make_unique<AllBits>();
    all_bits->rabitq.reset(IndexRaBitQ::get_distance_computer());
    return all_bits.release();
  }
};

// A search of an HNSW that computes by all bits only the distances that can matter finds nearly
// what one that computes all of them finds: a row that is out by its first bits leads the search on
// by its distance by those.
TEST(FaissRaBitQTest, HnswReadsAllBitsOnlyOfRowsThatCanBeResults) {
  constexpr int kRows = 5000, kQueries = 100, kK = 10, kWideDim = 256;
  std::mt19937 rng(9);
  const auto rows = Row(&rng, static_cast<size_t>(kRows) * kWideDim);
  const auto queries = Row(&rng, static_cast<size_t>(kQueries) * kWideDim);
  for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
    faiss::IndexHNSWFlat graph(kWideDim, 16, metric);
    graph.add(kRows, rows.data());
    for (int bits : {2, 4, 8}) {
      faiss::IndexRaBitQ two_steps(kWideDim, metric, bits);
      AllBitsStorage all_bits(kWideDim, metric, bits);
      std::vector<faiss::idx_t> ids[2];
      size_t distances[2];
      faiss::IndexRaBitQ* storages[] = {&two_steps, &all_bits};
      for (int s = 0; s < 2; s++) {
        storages[s]->train(kRows, rows.data());
        storages[s]->add(kRows, rows.data());
        faiss::IndexHNSW index(storages[s], 16);
        index.hnsw = graph.hnsw;
        index.hnsw.efSearch = 100;
        index.ntotal = kRows;
        ids[s].resize(kQueries * kK);
        std::vector<float> scores(kQueries * kK);
        faiss::hnsw_stats.reset();
        index.search(kQueries, queries.data(), kK, scores.data(), ids[s].data());
        distances[s] = faiss::hnsw_stats.ndis;
        // Every score is the distance by all bits, never an estimate by the first ones.
        std::unique_ptr<faiss::DistanceComputer> by_all_bits(two_steps.get_distance_computer());
        for (int i = 0; i < kQueries * kK; i++) {
          if (i % kK == 0) by_all_bits->set_query(queries.data() + i / kK * kWideDim);
          ASSERT_EQ(scores[i], (*by_all_bits)(ids[s][i])) << metric << " bits " << bits;
        }
      }
      int shared = 0;
      for (int q = 0; q < kQueries; q++) {
        for (int i = 0; i < kK; i++) {
          const auto* other = ids[1].data() + q * kK;
          shared += std::count(other, other + kK, ids[0][q * kK + i]);
        }
      }
      EXPECT_GE(shared, kQueries * kK * 0.88) << metric << " bits " << bits;
      // One distance by a bit for each row met, and another by all of them for some.
      EXPECT_LT(distances[0], distances[1] * 1.6) << metric << " bits " << bits;
      EXPECT_GT(distances[0], distances[1] * 1.0) << metric << " bits " << bits;
    }
  }
}

// A scan runs a few rows behind what it fetches: none is left out or met twice in a list of any
// length, whichever rows a filter passes.
TEST(FaissRaBitQTest, AnIvfScanMeetsEveryRowOnce) {
  constexpr int kMaxRows = 40;
  std::mt19937 rng(11);
  const auto rows = Row(&rng, kMaxRows * kDim), query = Row(&rng, kDim);
  const std::vector<float> centroid(kDim);
  for (int bits : {1, 2, 8}) {
    for (int n = 0; n <= kMaxRows; n++) {
      faiss::IndexFlatL2 quantizer(kDim);
      quantizer.add(1, centroid.data());
      faiss::IndexIVFRaBitQ index(&quantizer, kDim, 1, faiss::METRIC_L2, /*own_invlists=*/true,
                                  bits);
      index.is_trained = true;
      index.add(n, rows.data());
      for (int step : {1, 2, 3, 50}) {
        std::vector<faiss::idx_t> passing;
        for (int i = step - 1; i < n; i += step) passing.push_back(i);
        faiss::IDSelectorBatch selector(passing.size(), passing.data());
        for (int query_bits : {0, 4}) {
          faiss::IVFRaBitQSearchParameters params;
          params.qb = query_bits;
          if (step > 1) params.sel = &selector;
          // More results than rows: all of them.
          std::vector<faiss::idx_t> ids(kMaxRows + 10);
          std::vector<float> distances(ids.size());
          index.search(1, query.data(), ids.size(), distances.data(), ids.data(), &params);
          ids.erase(std::find(ids.begin(), ids.end(), -1), ids.end());
          std::sort(ids.begin(), ids.end());
          ASSERT_EQ(ids, passing) << bits << " bits, " << n << " rows, every " << step;
        }
      }
    }
  }
}

}  // namespace
}  // namespace tenann
