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

#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "faiss/Index.h"
#include "gtest/gtest.h"
#include "tenann/builder/index_builder.h"
#include "tenann/common/seq_view.h"
#include "tenann/factory/index_factory.h"
#include "tenann/store/index_meta.h"

#ifndef TENANN_HAS_CENTROID_TRAINING_STATS
#error "index_builder.h must define TENANN_HAS_CENTROID_TRAINING_STATS for callers"
#endif

namespace tenann {

namespace {

constexpr int kDim = 32;
constexpr int kNlist = 64;
constexpr size_t kRows = 10000;

// An IVF builder and its clustering: plain for L2 and cosine over L2, spherical for cosine over
// inner product.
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

IndexMeta MakeMeta(const Config& config) {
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
  meta.index_writer_options()["write_index_cache"] = false;
  meta.index_writer_options()["cosine_backend"] = config.cosine_backend;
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

// Builds the index file through the builder and returns how its centroids were trained, which the
// builder knows once Flush() has trained them.
CentroidTrainingStats Build(const IndexMeta& meta, const std::vector<float>& x,
                            const std::string& path) {
  const auto ids = RowIds(x.size() / kDim);
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->EnableCustomRowId().Open(path).Add({RowsView(x)}, ids.data());
  EXPECT_EQ(builder->centroid_training_stats().trainer, CentroidTrainer::kNone);
  EXPECT_EQ(builder->centroid_training_stats().seconds, 0);
  builder->Flush();
  const CentroidTrainingStats stats = builder->centroid_training_stats();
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

class IvfCentroidTrainingTest : public ::testing::Test {
 protected:
  void TearDown() override {
    for (const auto& path : {kmeans_path_, other_path_}) std::remove(path.c_str());
  }

  const std::string kmeans_path_ = "/tmp/tenann_ivf_centroid_training_test_kmeans.index";
  const std::string other_path_ = "/tmp/tenann_ivf_centroid_training_test_other.index";
};

}  // namespace

// The builder trains the centroids itself, then lets faiss train the rest: it writes the file
// faiss's own train() gives, byte for byte, and reports k-means and its time.
TEST_F(IvfCentroidTrainingTest, KMeansWritesTheFileOfFaissTrain) {
  const auto x = ClusteredRows(kRows, 3);
  for (const Config& config : kConfigs) {
    SCOPED_TRACE(Name(config));
    BuildWithFaissTrain(MakeMeta(config), x, other_path_);
    const std::string expected = ReadFile(other_path_);
    ASSERT_FALSE(expected.empty());
    const auto stats = Build(MakeMeta(config), x, kmeans_path_);
    EXPECT_EQ(stats.trainer, CentroidTrainer::kKMeans);
    EXPECT_STREQ(CentroidTrainerName(stats.trainer), "kmeans");
    EXPECT_GT(stats.seconds, 0);
    EXPECT_TRUE(ReadFile(kmeans_path_) == expected);
  }
}

}  // namespace tenann
