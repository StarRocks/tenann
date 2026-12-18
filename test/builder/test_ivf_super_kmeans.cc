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
#include <random>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexIVFFlat.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/utils/distances.h"
#include "gtest/gtest.h"
#include "tenann/common/seq_view.h"
#include "tenann/factory/index_factory.h"
#include "tenann/index/internal/ivf_train.h"
#include "tenann/store/index_meta.h"

namespace tenann {

namespace {

constexpr int kDim = 128;
constexpr int kNlist = 1024;
constexpr size_t kRows = kNlist * 40;
constexpr size_t kQueries = 200;
constexpr int kTopK = 10;

// Rows around 4096 Gaussian centers, so that IVF search has structure to find.
std::vector<float> ClusteredRows(size_t n, int seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> centers(4096 * kDim);
  for (auto& v : centers) v = normal(rng) * 4;
  std::uniform_int_distribution<int> pick(0, 4095);
  std::vector<float> x(n * kDim);
  for (size_t i = 0; i < n; i++) {
    const float* c = centers.data() + pick(rng) * kDim;
    for (int j = 0; j < kDim; j++) x[i * kDim + j] = c[j] + normal(rng);
  }
  return x;
}

std::vector<float> Normalized(std::vector<float> x) {
  faiss::fvec_renorm_L2(kDim, x.size() / kDim, x.data());
  return x;
}

IndexMeta IvfMeta(IndexType type, MetricType metric, bool super_kmeans) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.SetIndexType(type);
  meta.common_params()["dim"] = kDim;
  meta.common_params()["metric_type"] = metric;
  meta.common_params()["is_vector_normed"] = false;
  meta.index_params()["nlist"] = kNlist;
  meta.index_params()["nbits"] = 8;
  if (type == IndexType::kFaissIvfPq) meta.index_params()["M"] = kDim / 4;
  meta.index_writer_options()["write_index_cache"] = false;
  meta.index_writer_options()["ivf_super_kmeans"] = super_kmeans;
  return meta;
}

std::vector<float> Centroids(const faiss::IndexIVF& ivf) {
  std::vector<float> c(kNlist * kDim);
  ivf.quantizer->reconstruct_n(0, kNlist, c.data());
  return c;
}

struct Built {
  std::shared_ptr<IndexBuilder> builder;
  faiss::Index* index;
  faiss::IndexIVF* ivf;
};

Built Build(const IndexMeta& meta, const std::vector<float>& rows) {
  Built b;
  b.builder = IndexFactory::CreateBuilderFromMeta(meta);
  ArraySeqView view{.data = reinterpret_cast<uint8_t*>(const_cast<float*>(rows.data())),
                    .dim = kDim,
                    .size = static_cast<uint32_t>(rows.size() / kDim),
                    .elem_type = PrimitiveType::kFloatType};
  b.builder->Open().Add({view}).Flush();
  b.index = static_cast<faiss::Index*>(b.builder->index_ref()->index_raw());
  auto* transform = dynamic_cast<faiss::IndexPreTransform*>(b.index);
  b.ivf = dynamic_cast<faiss::IndexIVF*>(transform != nullptr ? transform->index : b.index);
  return b;
}

// Recall@10 of an nprobe-32 search against the exact L2 top 10 over |exact_rows| (the normalized
// rows and queries for cosine).
float Recall(faiss::Index* index, faiss::IndexIVF* ivf, const std::vector<float>& queries,
             const std::vector<float>& exact_rows, const std::vector<float>& exact_queries) {
  std::vector<float> gd(kQueries * kTopK);
  std::vector<faiss::idx_t> gi(kQueries * kTopK);
  faiss::float_maxheap_array_t res{kQueries, kTopK, gi.data(), gd.data()};
  faiss::knn_L2sqr(exact_queries.data(), exact_rows.data(), kDim, kQueries, kRows, &res);
  ivf->nprobe = 32;
  std::vector<float> d(kQueries * kTopK);
  std::vector<faiss::idx_t> ids(kQueries * kTopK);
  index->search(kQueries, queries.data(), kTopK, d.data(), ids.data());
  size_t hit = 0;
  for (size_t q = 0; q < kQueries; q++) {
    for (int i = 0; i < kTopK; i++) {
      hit += std::count(gi.begin() + q * kTopK, gi.begin() + (q + 1) * kTopK, ids[q * kTopK + i]);
    }
  }
  return static_cast<float>(hit) / (kQueries * kTopK);
}

class IvfSuperKMeansTest : public ::testing::Test {
 protected:
  void SetUp() override {
    saved_threads_ = omp_get_max_threads();
    omp_set_num_threads(8);
  }
  void TearDown() override { omp_set_num_threads(saved_threads_); }

  int saved_threads_ = 1;
};

}  // namespace

TEST_F(IvfSuperKMeansTest, UseSuperKMeansOnlyWhereItIsFasterInNoMoreMemory) {
  auto ivf = [](int d, int nlist, faiss::MetricType metric) {
    return std::make_unique<faiss::IndexIVFFlat>(new faiss::IndexFlat(d, metric), d, nlist, metric);
  };
  const faiss::idx_t subsampled = kNlist * 256 + 1;
  auto l2 = ivf(kDim, kNlist, faiss::METRIC_L2);
  EXPECT_TRUE(UseSuperKMeans(*l2, subsampled, 8, false));
  EXPECT_TRUE(UseSuperKMeans(*l2, subsampled, 4, false));
  EXPECT_FALSE(UseSuperKMeans(*l2, subsampled, 2, false));
  // Not subsampled: only when SuperKMeans may rotate the rows in place.
  EXPECT_FALSE(UseSuperKMeans(*l2, kRows, 8, false));
  EXPECT_TRUE(UseSuperKMeans(*l2, kRows, 8, true));
  EXPECT_FALSE(UseSuperKMeans(*l2, kNlist - 1, 8, true));
  EXPECT_FALSE(UseSuperKMeans(*ivf(kDim, 512, faiss::METRIC_L2), subsampled, 8, false));
  EXPECT_FALSE(UseSuperKMeans(*ivf(96, kNlist, faiss::METRIC_L2), subsampled, 8, false));
  EXPECT_FALSE(UseSuperKMeans(*ivf(kDim, kNlist, faiss::METRIC_INNER_PRODUCT), subsampled, 8, false));
  l2->cp.spherical = true;
  EXPECT_FALSE(UseSuperKMeans(*l2, subsampled, 8, false));
}

// L2 rows past the subsampling threshold (lowered here to keep the test small): the centroids come
// from SuperKMeans, which leaves the rows as they were, and search is as good as with Lloyd's.
TEST_F(IvfSuperKMeansTest, L2SubsampledRowsTrainWithSuperKMeans) {
  const auto rows = ClusteredRows(kRows, 1);
  const auto queries = ClusteredRows(kQueries, 2);
  auto make = [] {
    auto ivf = std::make_unique<faiss::IndexIVFFlat>(new faiss::IndexFlatL2(kDim), kDim, kNlist);
    ivf->own_fields = true;
    ivf->cp.max_points_per_centroid = 32;
    return ivf;
  };
  auto lloyd = make();
  lloyd->train(kRows, rows.data());
  lloyd->add(kRows, rows.data());
  auto skm = make();
  const auto rows_before = rows;
  ASSERT_TRUE(TrainIvfCentroidsWithSuperKMeans(skm.get(), kRows, rows.data()));
  EXPECT_EQ(rows, rows_before);
  skm->train(kRows, rows.data());
  skm->add(kRows, rows.data());

  EXPECT_NE(Centroids(*lloyd), Centroids(*skm));
  const float r_lloyd = Recall(lloyd.get(), lloyd.get(), queries, rows, queries);
  const float r_skm = Recall(skm.get(), skm.get(), queries, rows, queries);
  EXPECT_GT(r_lloyd, 0.5f);
  EXPECT_GE(r_skm, r_lloyd - 0.03f) << "lloyd " << r_lloyd;
}

// Cosine on raw rows, built through the builder: SuperKMeans clusters the normalized copy (in place,
// as the rows are not subsampled), so the centroids are unit length, and search is as good.
TEST_F(IvfSuperKMeansTest, CosineOnRawRowsTrainsWithSuperKMeans) {
  const auto rows = ClusteredRows(kRows, 3);
  const auto queries = ClusteredRows(kQueries, 4);
  const auto unit_rows = Normalized(rows), unit_queries = Normalized(queries);
  for (auto type : {IndexType::kFaissIvfSq, IndexType::kFaissIvfPq}) {
    SCOPED_TRACE(static_cast<int>(type));
    auto lloyd = Build(IvfMeta(type, MetricType::kCosineSimilarity, false), rows);
    auto skm = Build(IvfMeta(type, MetricType::kCosineSimilarity, true), rows);
    const auto centroids = Centroids(*skm.ivf);
    EXPECT_NE(Centroids(*lloyd.ivf), centroids);
    float max_norm = 0;
    for (int c = 0; c < kNlist; c++) {
      max_norm = std::max(max_norm, faiss::fvec_norm_L2sqr(centroids.data() + c * kDim, kDim));
    }
    EXPECT_LE(max_norm, 1.0f + 1e-4f);
    EXPECT_EQ(skm.index->ntotal, kRows);
    const float r_lloyd = Recall(lloyd.index, lloyd.ivf, queries, unit_rows, unit_queries);
    const float r_skm = Recall(skm.index, skm.ivf, queries, unit_rows, unit_queries);
    // PQ codes of 4 dimensions each cap recall well below SQ8's.
    EXPECT_GT(r_lloyd, type == IndexType::kFaissIvfPq ? 0.3f : 0.5f);
    EXPECT_GE(r_skm, r_lloyd - 0.03f) << "lloyd " << r_lloyd;
  }
}

// Lloyd stays in charge where SuperKMeans would be slower or need more memory: the centroids match
// the switch-off build.
TEST_F(IvfSuperKMeansTest, FallsBackToLloyd) {
  const auto rows = ClusteredRows(kRows, 5);
  auto same_as_off = [&](MetricType metric) {
    auto off = Build(IvfMeta(IndexType::kFaissIvfSq, metric, false), rows);
    auto on = Build(IvfMeta(IndexType::kFaissIvfSq, metric, true), rows);
    EXPECT_EQ(Centroids(*off.ivf), Centroids(*on.ivf));
  };
  {
    SCOPED_TRACE("inner product");
    same_as_off(MetricType::kInnerProduct);
  }
  {
    SCOPED_TRACE("L2 rows not subsampled: SuperKMeans would copy them");
    same_as_off(MetricType::kL2Distance);
  }
  {
    SCOPED_TRACE("too few threads");
    omp_set_num_threads(2);
    same_as_off(MetricType::kCosineSimilarity);
  }
}

}  // namespace tenann
