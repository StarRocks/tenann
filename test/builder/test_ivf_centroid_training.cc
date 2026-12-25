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
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "faiss/Index.h"
#include "faiss/IndexFlat.h"
#include "faiss/IndexIVF.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/utils/distances.h"
#include "gtest/gtest.h"
#include "tenann/builder/index_builder.h"
#include "tenann/common/error.h"
#include "tenann/common/seq_view.h"
#include "tenann/factory/ann_searcher_factory.h"
#include "tenann/factory/index_factory.h"
#include "tenann/index/parameters.h"
#include "tenann/store/index_meta.h"

#ifndef TENANN_HAS_CENTROID_TRAINING_STATS
#error "index_builder.h must define TENANN_HAS_CENTROID_TRAINING_STATS for callers"
#endif

namespace tenann {

namespace {

constexpr int kDim = 32;
constexpr int kNlist = 64;
constexpr int kNprobe = 6;
constexpr int kTopK = 10;
constexpr size_t kRows = 10000;
constexpr size_t kQueries = 200;
constexpr int kNoOption = -1;

// An IVF builder and its metric. k-means is plain for L2 and cosine over L2, spherical for cosine
// over inner product; e-means is spherical for cosine on both backends.
struct Config {
  IndexType type;
  MetricType metric;
  const char* cosine_backend;
};

const Config kConfigs[] = {
    {IndexType::kFaissIvfPq, MetricType::kL2Distance, "l2"},
    {IndexType::kFaissIvfPq, MetricType::kCosineSimilarity, "inner_product"},
    {IndexType::kFaissIvfSq, MetricType::kL2Distance, "l2"},
    {IndexType::kFaissIvfSq, MetricType::kCosineSimilarity, "l2"},
    {IndexType::kFaissIvfSq, MetricType::kCosineSimilarity, "inner_product"},
};

std::string Name(const Config& config) {
  return std::string(config.type == IndexType::kFaissIvfPq ? "ivfpq" : "ivfsq") + "_" +
         (config.metric == MetricType::kL2Distance ? "l2" : "cosine") + "_" + config.cosine_backend;
}

IndexMeta MakeMeta(const Config& config, int emeans_epochs) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.SetIndexType(config.type);
  meta.common_params()["dim"] = kDim;
  meta.common_params()["metric_type"] = config.metric;
  meta.common_params()["is_vector_normed"] = false;
  meta.index_params()["nlist"] = kNlist;
  meta.index_params()["nbits"] = 8;
  if (config.type == IndexType::kFaissIvfPq) meta.index_params()["M"] = 8;
  meta.search_params()["nprobe"] = kNprobe;
  meta.index_writer_options()["write_index_cache"] = false;
  meta.index_writer_options()["cosine_backend"] = config.cosine_backend;
  if (emeans_epochs != kNoOption) {
    meta.index_writer_options()[IndexWriterOptions::emeans_epochs_key] = emeans_epochs;
  }
  meta.index_reader_options()["cache_index_file"] = false;
  return meta;
}

// n rows around 150 random points; nearby rows share a point, so the lists a query probes matter.
std::vector<float> ClusteredRows(size_t n, int seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> points(150 * kDim);
  for (auto& v : points) v = normal(rng);
  std::vector<float> x(n * kDim);
  for (size_t i = 0; i < n; i++) {
    const size_t point = rng() % 150;
    for (int t = 0; t < kDim; t++) x[i * kDim + t] = points[point * kDim + t] + 0.7f * normal(rng);
  }
  return x;
}

ArraySeqView RowsView(const std::vector<float>& x) {
  return ArraySeqView{.data = reinterpret_cast<const uint8_t*>(x.data()),
                      .dim = kDim,
                      .size = static_cast<uint32_t>(x.size() / kDim),
                      .elem_type = PrimitiveType::kFloatType};
}

std::vector<int64_t> RowIds(size_t n) {
  std::vector<int64_t> ids(n);
  std::iota(ids.begin(), ids.end(), 1000);
  return ids;
}

// Squared norms of the coarse centroids of the builder's index.
std::vector<float> CentroidNorms(IndexBuilder* builder) {
  auto* index = static_cast<faiss::Index*>(builder->index_ref()->index_raw());
  if (auto* transform = dynamic_cast<faiss::IndexPreTransform*>(index)) index = transform->index;
  const auto* flat =
      dynamic_cast<faiss::IndexFlat*>(dynamic_cast<faiss::IndexIVF&>(*index).quantizer);
  std::vector<float> norms(flat->ntotal);
  faiss::fvec_norms_L2sqr(norms.data(), flat->get_xb(), kDim, flat->ntotal);
  return norms;
}

// Builds the index file through the builder and returns how its centroids were trained, which the
// builder knows once Flush() has trained them.
CentroidTrainingStats Build(const IndexMeta& meta, const std::vector<float>& x,
                            const std::string& path, std::vector<float>* centroid_norms = nullptr) {
  const auto ids = RowIds(x.size() / kDim);
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->EnableCustomRowId().Open(path).Add({RowsView(x)}, ids.data());
  EXPECT_EQ(builder->centroid_training_stats().trainer, CentroidTrainer::kNone);
  EXPECT_EQ(builder->centroid_training_stats().seconds, 0);
  builder->Flush();
  const CentroidTrainingStats stats = builder->centroid_training_stats();
  if (centroid_norms != nullptr) *centroid_norms = CentroidNorms(builder.get());
  builder->Close();
  return stats;
}

// Builds it as the builder did before it trained the centroids itself: faiss's train(), then add.
void BuildWithFaissTrain(const IndexMeta& meta, const std::vector<float>& x,
                         const std::string& path) {
  const auto ids = RowIds(x.size() / kDim);
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->EnableCustomRowId().Open(path);
  static_cast<faiss::Index*>(builder->index_ref()->index_raw())->train(x.size() / kDim, x.data());
  builder->Add({RowsView(x)}, ids.data()).Flush().Close();
}

std::string ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  EXPECT_TRUE(file.good()) << path;
  return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

// Ids of the exact nearest rows of each query, by L2 or by cosine.
std::vector<int64_t> ExactNeighbors(std::vector<float> x, std::vector<float> queries,
                                    MetricType metric) {
  const bool cosine = metric == MetricType::kCosineSimilarity;
  if (cosine) {
    faiss::fvec_renorm_L2(kDim, x.size() / kDim, x.data());
    faiss::fvec_renorm_L2(kDim, queries.size() / kDim, queries.data());
  }
  faiss::IndexFlat index(kDim, cosine ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
  index.add(x.size() / kDim, x.data());
  std::vector<float> distances(kQueries * kTopK);
  std::vector<int64_t> labels(kQueries * kTopK);
  index.search(kQueries, queries.data(), kTopK, distances.data(), labels.data());
  for (auto& label : labels) label += 1000;
  return labels;
}

// Recall@10 of the index file, read and searched through the searcher.
double Recall(const IndexMeta& meta, const std::string& path, const std::vector<float>& queries,
              const std::vector<int64_t>& exact) {
  auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
  searcher->ReadIndex(path);
  size_t hits = 0;
  for (size_t q = 0; q < kQueries; q++) {
    PrimitiveSeqView query{.data = reinterpret_cast<const uint8_t*>(&queries[q * kDim]),
                           .size = kDim,
                           .elem_type = PrimitiveType::kFloatType};
    std::vector<int64_t> ids(kTopK, -1);
    searcher->AnnSearch(query, kTopK, ids.data());
    for (int64_t id : ids) {
      hits += std::count(&exact[q * kTopK], &exact[(q + 1) * kTopK], id);
    }
  }
  return static_cast<double>(hits) / (kQueries * kTopK);
}

class IvfCentroidTrainingTest : public ::testing::Test {
 protected:
  void SetUp() override { saved_threads_ = omp_get_max_threads(); }
  void TearDown() override {
    omp_set_num_threads(saved_threads_);
    for (const auto& path : {emeans_path_, kmeans_path_, other_path_}) std::remove(path.c_str());
  }

  int saved_threads_ = 1;
  const std::string emeans_path_ = "/tmp/tenann_ivf_centroid_training_test_emeans.index";
  const std::string kmeans_path_ = "/tmp/tenann_ivf_centroid_training_test_kmeans.index";
  const std::string other_path_ = "/tmp/tenann_ivf_centroid_training_test_other.index";
};

}  // namespace

// Built with emeans_epochs = 2, IVF-PQ and IVF-SQ report e-means, and read back by the searcher
// they recall the exact neighbors as the k-means build does. Cosine over inner product gets unit
// centroids; over L2 the centroids are the means of their rows, inside the unit sphere. Same file
// on 1 and 8 threads.
TEST_F(IvfCentroidTrainingTest, EmeansBuildsAnIndexAsGoodAsKMeans) {
  const auto x = ClusteredRows(kRows, 1);
  const auto queries = ClusteredRows(kQueries, 2);
  for (const Config& config : kConfigs) {
    SCOPED_TRACE(Name(config));
    const auto exact = ExactNeighbors(x, queries, config.metric);

    const bool cosine = config.metric == MetricType::kCosineSimilarity;
    const bool l2_backend = std::string(config.cosine_backend) == "l2";
    std::vector<float> norms;
    const auto kmeans_stats = Build(MakeMeta(config, kNoOption), x, kmeans_path_, &norms);
    EXPECT_EQ(kmeans_stats.trainer, CentroidTrainer::kKMeans);
    if (l2_backend) EXPECT_GT(std::abs(norms[0] - 1), 0.01f);
    EXPECT_GT(kmeans_stats.seconds, 0);
    const double kmeans_recall = Recall(MakeMeta(config, kNoOption), kmeans_path_, queries, exact);

    const IndexMeta meta = MakeMeta(config, 2);
    omp_set_num_threads(8);
    const auto stats = Build(meta, x, emeans_path_, &norms);
    EXPECT_EQ(stats.trainer, CentroidTrainer::kEMeans);
    ASSERT_EQ(norms.size(), static_cast<size_t>(kNlist));
    for (float norm : norms) {
      if (cosine && !l2_backend) EXPECT_NEAR(norm, 1, 1e-4);
      if (cosine && l2_backend) EXPECT_LT(norm, 1 - 1e-3);
    }
    if (!cosine) EXPECT_GT(std::abs(norms[0] - 1), 0.01f);
    EXPECT_STREQ(CentroidTrainerName(stats.trainer), "emeans");
    EXPECT_GT(stats.seconds, 0);
    const double recall = Recall(meta, emeans_path_, queries, exact);
    EXPECT_GT(recall, 0.4);
    EXPECT_GT(recall, kmeans_recall - 0.03) << "k-means build: " << kmeans_recall;

    omp_set_num_threads(1);
    Build(meta, x, other_path_);
    EXPECT_TRUE(ReadFile(emeans_path_) == ReadFile(other_path_)) << "1 and 8 threads differ";
    omp_set_num_threads(saved_threads_);
  }
}

// Without the option, or with 0, the builder writes the file faiss's own train() gives, byte for
// byte, and reports k-means: that path is the one it had.
TEST_F(IvfCentroidTrainingTest, KMeansWritesTheFileOfFaissTrain) {
  const auto x = ClusteredRows(kRows, 3);
  for (const Config& config : kConfigs) {
    SCOPED_TRACE(Name(config));
    BuildWithFaissTrain(MakeMeta(config, kNoOption), x, other_path_);
    const std::string expected = ReadFile(other_path_);
    ASSERT_FALSE(expected.empty());
    for (int epochs : {kNoOption, 0}) {
      const auto stats = Build(MakeMeta(config, epochs), x, kmeans_path_);
      EXPECT_EQ(stats.trainer, CentroidTrainer::kKMeans);
      EXPECT_STREQ(CentroidTrainerName(stats.trainer), "kmeans");
      EXPECT_GT(stats.seconds, 0);
      EXPECT_TRUE(ReadFile(kmeans_path_) == expected) << "emeans_epochs " << epochs;
    }
  }
}

// When e-means cannot run, k-means trains the centroids as without the option: the same file at
// 20 rows per centroid, the same error with fewer rows than centroids or a NaN.
TEST_F(IvfCentroidTrainingTest, EmeansFallsBackToKMeans) {
  const auto few = ClusteredRows(20 * kNlist, 4);
  const auto fewer = ClusteredRows(kNlist - 1, 5);
  const auto with_nan = [] {
    auto x = ClusteredRows(kRows, 6);
    x[kDim * (kRows - 1)] = std::numeric_limits<float>::quiet_NaN();
    return x;
  }();
  for (const Config& config : kConfigs) {
    SCOPED_TRACE(Name(config));
    Build(MakeMeta(config, kNoOption), few, kmeans_path_);
    const auto stats = Build(MakeMeta(config, 2), few, emeans_path_);
    EXPECT_EQ(stats.trainer, CentroidTrainer::kKMeans);
    EXPECT_GT(stats.seconds, 0);
    EXPECT_TRUE(ReadFile(emeans_path_) == ReadFile(kmeans_path_));

    for (const auto* rows : {&fewer, &with_nan}) {
      std::string error, error_with_option;
      try {
        Build(MakeMeta(config, kNoOption), *rows, kmeans_path_);
      } catch (const Error& e) {
        error = e.message();
      }
      try {
        Build(MakeMeta(config, 2), *rows, emeans_path_);
      } catch (const Error& e) {
        error_with_option = e.message();
      }
      EXPECT_FALSE(error.empty());
      EXPECT_EQ(error, error_with_option);
    }
  }
}

}  // namespace tenann
