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

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "faiss/Clustering.h"
#include "faiss/IndexFlat.h"
#include "faiss/utils/distances.h"
#include "gtest/gtest.h"
#include "tenann/index/internal/emeans.h"
#include "test/alloc_failure_injector.h"

namespace tenann {

namespace {

// n rows around `centers` random points, each row `spread` per dimension away from its point.
std::vector<float> Blobs(size_t n, int d, int centers, float spread, int seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> points(static_cast<size_t>(centers) * d);
  for (auto& v : points) v = normal(rng);
  std::vector<float> x(n * d);
  for (size_t i = 0; i < n; i++) {
    for (int t = 0; t < d; t++) x[i * d + t] = points[(i % centers) * d + t] + spread * normal(rng);
  }
  return x;
}

// The k-means an IVF index trains its centroids with: faiss, 10 iterations.
std::vector<float> KMeans(const std::vector<float>& x, int d, int k, bool spherical) {
  faiss::ClusteringParameters cp;
  cp.niter = 10;
  cp.spherical = spherical;
  faiss::Clustering clustering(d, k, cp);
  faiss::IndexFlat index(d, spherical ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
  clustering.train(x.size() / d, x.data(), index);
  return clustering.centroids;
}

std::vector<float> Emeans(const std::vector<float>& x, int d, int k, bool spherical,
                          EmeansStats* stats = nullptr) {
  EmeansOptions options;
  options.spherical = spherical;
  std::vector<float> centroids;
  std::string reason;
  EXPECT_TRUE(TrainEmeans(d, k, x.size() / d, x.data(), options, &centroids, &reason, stats))
      << reason;
  EXPECT_EQ(centroids.size(), static_cast<size_t>(k) * d);
  return centroids;
}

// Mean squared distance of the rows to their nearest centroid.
double MeanSquaredError(const std::vector<float>& x, int d, const std::vector<float>& centroids) {
  const size_t n = x.size() / d;
  faiss::IndexFlatL2 index(d);
  index.add(centroids.size() / d, centroids.data());
  std::vector<float> distances(n);
  std::vector<faiss::idx_t> labels(n);
  index.search(n, x.data(), 1, distances.data(), labels.data());
  return std::accumulate(distances.begin(), distances.end(), 0.0) / n;
}

class EmeansTest : public ::testing::Test {
 protected:
  void SetUp() override { saved_threads_ = omp_get_max_threads(); }
  void TearDown() override { omp_set_num_threads(saved_threads_); }

  int saved_threads_ = 1;
};

}  // namespace

// On clustered rows, 3 passes reach the error of 10 k-means iterations, on a sample of the rows
// (64 centroids) and on all of them (200). The spherical variant returns unit centroids, or the
// means of their rows when asked for them.
TEST_F(EmeansTest, ReachesTheErrorOfKMeans) {
  const int d = 32;
  const size_t n = 30000;
  for (bool spherical : {false, true}) {
    auto x = Blobs(n, d, 120, 0.6f, 1);
    if (spherical) faiss::fvec_renorm_L2(d, n, x.data());
    for (int k : {64, 200}) {
      SCOPED_TRACE(testing::Message() << "spherical " << spherical << " k " << k);
      const auto centroids = Emeans(x, d, k, spherical);
      const double error = MeanSquaredError(x, d, centroids);
      const double kmeans_error = MeanSquaredError(x, d, KMeans(x, d, k, spherical));
      EXPECT_LT(error, 1.03 * kmeans_error);
      EXPECT_GT(error, 0.8 * kmeans_error);
      for (int j = 0; spherical && j < k; j++) {
        EXPECT_NEAR(faiss::fvec_norm_L2sqr(&centroids[static_cast<size_t>(j) * d], d), 1.0, 1e-5);
      }
      if (spherical) {
        // Asked for the means instead, the centroids of unit rows fall inside the unit sphere.
        EmeansOptions options;
        options.spherical = true;
        options.unit_centroids = false;
        std::vector<float> means;
        std::string reason;
        ASSERT_TRUE(TrainEmeans(d, k, n, x.data(), options, &means, &reason, nullptr)) << reason;
        for (int j = 0; j < k; j++) {
          EXPECT_LT(faiss::fvec_norm_L2sqr(&means[static_cast<size_t>(j) * d], d), 1.0 - 1e-4);
        }
      }
    }
  }
}

// Same centroids and same distances (their sum), to the bit, on 1, 3 and 8 threads, every parallel
// step on several. With 300 clusters for 1100 centroids, centroids still move in the last pass.
TEST_F(EmeansTest, SameCentroidsOnAnyThreadCount) {
  const int d = 72, k = 1100;
  const size_t n = 45000;
  for (bool spherical : {false, true}) {
    SCOPED_TRACE(spherical);
    auto x = Blobs(n, d, 300, 0.5f, 2);
    if (spherical) faiss::fvec_renorm_L2(d, n, x.data());
    omp_set_num_threads(1);
    EmeansStats stats;
    const auto centroids = Emeans(x, d, k, spherical, &stats);
    EXPECT_GT(stats.last_pass_splits, 0u);
    for (int threads : {3, 8}) {
      omp_set_num_threads(threads);
      EmeansStats threaded_stats;
      EXPECT_EQ(centroids, Emeans(x, d, k, spherical, &threaded_stats)) << threads << " threads";
      EXPECT_EQ(stats.objective, threaded_stats.objective) << threads << " threads";
      EXPECT_EQ(stats.splits, threaded_stats.splits) << threads << " threads";
    }
  }
}

// What the last pass leaves when centroids still move in it: each centroid is the mean of the rows
// counted in it, and those are the rows near it now. A row counted where its centroid was before a
// split moved it is 10 times farther from it than from its nearest centroid; one kept by a donor
// that was split, 1.3 times.
TEST_F(EmeansTest, CentroidsAreTheMeansOfTheRowsNearThem) {
  const int d = 72, k = 1100;
  const size_t n = 45000;
  for (bool spherical : {false, true}) {
    SCOPED_TRACE(spherical);
    auto x = Blobs(n, d, 300, 0.5f, 2);
    if (spherical) faiss::fvec_renorm_L2(d, n, x.data());
    EmeansOptions options;
    options.spherical = spherical;
    options.unit_centroids = false;
    std::vector<float> centroids;
    std::string reason;
    EmeansStats stats;
    std::vector<int32_t> labels;
    ASSERT_TRUE(TrainEmeans(d, k, n, x.data(), options, &centroids, &reason, &stats, &labels))
        << reason;
    ASSERT_GT(stats.last_pass_splits, 0u);
    ASSERT_EQ(labels.size(), n);

    std::vector<double> sums(centroids.size(), 0);
    std::vector<int> counts(k, 0);
    for (size_t i = 0; i < n; i++) {
      ASSERT_GE(labels[i], 0);
      ASSERT_LT(labels[i], k);
      counts[labels[i]]++;
      for (int t = 0; t < d; t++) sums[size_t(labels[i]) * d + t] += x[i * d + t];
    }
    for (int j = 0; j < k; j++) {
      ASSERT_GT(counts[j], 0) << "centroid " << j;
      for (int t = 0; t < d; t++) {
        const size_t at = size_t(j) * d + t;
        ASSERT_NEAR(centroids[at], sums[at] / counts[j], 1e-5) << "centroid " << j;
      }
    }

    faiss::IndexFlatL2 index(d);
    index.add(k, centroids.data());
    std::vector<float> nearest(n);
    std::vector<faiss::idx_t> ids(n);
    index.search(n, x.data(), 1, nearest.data(), ids.data());
    double farthest = 0;
    for (size_t i = 0; i < n; i++) {
      const float own = faiss::fvec_L2sqr(&x[i * d], &centroids[size_t(labels[i]) * d], d);
      farthest = std::max(farthest, double(own) / nearest[i]);
    }
    EXPECT_LT(farthest, 1.2);
  }
}

// Rows with 8 distinct values for 16 centroids: spare centroids land on copies of others and are
// nudged off them. The centroids stay finite and tell the values apart.
TEST_F(EmeansTest, HandlesDuplicateRows) {
  const int d = 8, k = 16;
  const size_t n = 1000;
  const auto values = Blobs(8, d, 8, 1.0f, 4);
  std::vector<float> x(n * d);
  for (size_t i = 0; i < n; i++) std::copy_n(&values[(i % 8) * d], d, &x[i * d]);
  for (bool spherical : {false, true}) {
    SCOPED_TRACE(spherical);
    if (spherical) faiss::fvec_renorm_L2(d, n, x.data());
    EmeansStats stats;
    const auto centroids = Emeans(x, d, k, spherical, &stats);
    EXPECT_GT(stats.splits, 0u);
    for (float v : centroids) ASSERT_TRUE(std::isfinite(v));
    EXPECT_LT(MeanSquaredError(x, d, centroids),
              0.2 * MeanSquaredError(x, d, Emeans(x, d, 1, spherical)));
  }
}

// It declines, with the cause and the centroids untouched: too few rows per centroid, a value that
// is not finite (sampled or not) or too large, no pass. One centroid is the mean of its rows.
TEST_F(EmeansTest, SaysWhyItCannotRun) {
  const int d = 8, k = 4;
  const size_t n = 2000;
  const auto x = Blobs(n, d, 4, 0.1f, 3);
  const std::vector<float> untouched = {42};
  std::vector<float> centroids = untouched;
  std::string reason;
  EmeansOptions options;

  EXPECT_FALSE(TrainEmeans(d, k, 39 * k - 1, x.data(), options, &centroids, &reason));
  EXPECT_NE(reason.find("rows per centroid"), std::string::npos) << reason;

  // The 2000 rows are sampled down to 1024; 1000 rows are all used, so the large value is met.
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float infinity = std::numeric_limits<float>::infinity();
  struct BadValue {
    float value;
    size_t rows, row;
  };
  for (const BadValue& bad : {BadValue{nan, n, 0}, BadValue{nan, n, n - 1},
                              BadValue{-infinity, n, n - 1}, BadValue{1e20f, 1000, 999}}) {
    auto y = x;
    y[bad.row * d + 3] = bad.value;
    EXPECT_FALSE(TrainEmeans(d, k, bad.rows, y.data(), options, &centroids, &reason)) << bad.value;
    EXPECT_NE(reason.find("not finite"), std::string::npos) << reason;
  }

  options.epochs = 0;
  EXPECT_FALSE(TrainEmeans(d, k, n, x.data(), options, &centroids, &reason));
  EXPECT_NE(reason.find("epochs"), std::string::npos) << reason;
  EXPECT_EQ(centroids, untouched);

  options = EmeansOptions();
  ASSERT_TRUE(TrainEmeans(d, 1, 200, x.data(), options, &centroids, &reason)) << reason;
  EXPECT_TRUE(reason.empty());
  ASSERT_EQ(centroids.size(), static_cast<size_t>(d));
  for (int t = 0; t < d; t++) {
    double mean = 0;
    for (size_t i = 0; i < 200; i++) mean += x[i * d + t];
    EXPECT_NEAR(centroids[t], mean / 200, 1e-4);
  }
}

// Whichever allocation fails, the training ends in std::bad_alloc and not the process, with the
// caller's centroids untouched, or does without the memory (std::stable_sort can). The next
// training is as good as the first.
TEST_F(EmeansTest, NoMemoryEndsInAnException) {
  const int d = 16, k = 100;
  const size_t n = 4000;
  omp_set_num_threads(4);
  for (bool spherical : {false, true}) {
    SCOPED_TRACE(spherical);
    auto x = Blobs(n, d, 80, 0.3f, 5);
    if (spherical) faiss::fvec_renorm_L2(d, n, x.data());
    EmeansOptions options;
    options.spherical = spherical;
    EmeansStats stats;
    const auto expected = Emeans(x, d, k, spherical, &stats);
    ASSERT_GT(stats.last_pass_splits, 0u);  // the closing handover allocates too

    const std::vector<float> untouched = {42};
    std::vector<float> centroids;
    std::string reason;
    AllocFailureInjector::Arm(0);
    TrainEmeans(d, k, n, x.data(), options, &centroids, &reason);
    const long total = AllocFailureInjector::Disarm();
    int thrown = 0;
    // The buffers at the start and the handover at the end one by one, the passes in between not.
    for (long at = 1; at <= total; at += at < 60 || at > total - 40 ? 1 : 11) {
      centroids = untouched;
      reason.clear();
      bool threw = false;
      AllocFailureInjector::Arm(at);
      try {
        TrainEmeans(d, k, n, x.data(), options, &centroids, &reason);
      } catch (const std::bad_alloc&) {
        threw = true;
      }
      AllocFailureInjector::Disarm();
      EXPECT_TRUE(AllocFailureInjector::fired()) << "allocation " << at;
      thrown += threw;
      EXPECT_EQ(centroids, threw ? untouched : expected) << "allocation " << at;
    }
    EXPECT_GT(thrown, 100);
    EXPECT_EQ(Emeans(x, d, k, spherical), expected);
  }
}

}  // namespace tenann
