// Copyright 2021-present StarRocks, Inc. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The HNSW builder with the PiPNN options: the graph built in one batch at Flush(), written as the
// same HNSW file and searched through the usual searcher; and every way it falls back to insertion.

#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/utils/distances.h"
#include "gtest/gtest.h"
#include "tenann/builder/graph_build_info.h"
#include "tenann/common/seq_view.h"
#include "tenann/factory/ann_searcher_factory.h"
#include "tenann/factory/index_factory.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/pipnn/hnsw_pipnn_build.h"
#include "tenann/index/internal/pipnn/int8_rows.h"
#include "tenann/index/parameters.h"
#include "tenann/store/index_meta.h"
#include "tenann/store/index_type.h"
#include "test/alloc_failure_injector.h"

namespace tenann {

namespace {

using Method = GraphBuildInfo::Method;
using Skip = GraphBuildInfo::PipnnSkip;

enum Quantizer { kFlat = 0, kSQ4 = 1, kSQ8 = 2, kPQ = 3 };

struct PipnnOptions {
  int fanout = 48;
  int candidates = 48;
  int min_rows = -1;  // not given
};

IndexMeta MakeMeta(uint32_t dim, MetricType metric, int quantizer, const PipnnOptions* pipnn,
                   const char* cosine_backend = "l2") {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.SetIndexType(IndexType::kFaissHnsw);
  meta.common_params()["dim"] = static_cast<int>(dim);
  meta.common_params()["is_vector_normed"] = false;
  meta.common_params()["metric_type"] = metric;
  meta.index_params()["M"] = 16;
  meta.index_params()["efConstruction"] = 40;
  meta.index_params()["quantizer"] = quantizer;
  if (quantizer == kPQ) {
    meta.index_params()["m_pq"] = static_cast<int>(dim / 2);
    meta.index_params()["nbits_pq"] = 6;  // 64 centroids: few enough to train on 4000 rows
  }
  meta.search_params()["efSearch"] = 64;
  meta.index_writer_options()["write_index_cache"] = false;
  meta.index_writer_options()["cosine_backend"] = cosine_backend;
  if (pipnn != nullptr) {
    meta.index_writer_options()["pipnn_fanout"] = pipnn->fanout;
    meta.index_writer_options()["pipnn_candidates"] = pipnn->candidates;
    if (pipnn->min_rows >= 0) meta.index_writer_options()["pipnn_min_rows"] = pipnn->min_rows;
  }
  meta.index_reader_options()["cache_index_file"] = false;
  return meta;
}

// Clusters whose rows vary along 8 directions, so that rows have near neighbors a graph can find.
std::vector<float> ClusteredVectors(size_t n, uint32_t dim, int seed) {
  constexpr size_t kLatent = 8, kClusters = 40;
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> centers(kClusters * dim), directions(kLatent * dim);
  for (auto& c : centers) c = g(rng);
  for (auto& a : directions) a = g(rng);
  std::vector<float> v(n * dim);
  for (size_t i = 0; i < n; i++) {
    const float* c = centers.data() + (i % kClusters) * dim;
    float z[kLatent];
    for (auto& x : z) x = g(rng);
    for (uint32_t j = 0; j < dim; j++) {
      float x = c[j];
      for (size_t l = 0; l < kLatent; l++) x += 0.3f * z[l] * directions[l * dim + j];
      v[i * dim + j] = x;
    }
  }
  return v;
}

// Unit rows of a reduction of inner product search to cosine, (y, sqrt(1 - |y|^2)), from items of
// very uneven weight: |y| is 0.02, but for one row in a hundred, where it is 1. All but 0.04% of
// the squared length of the others is the last coordinate. Coded around their center the rows
// lose that coordinate, but the one code range still has to reach the long rows, and leaves the
// others a step or two in every dimension.
std::vector<float> UnevenLengthRows(size_t n, uint32_t dim, int seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> v(n * dim);
  for (size_t i = 0; i < n; i++) {
    const float length = i % 100 == 0 ? 1.0f : 0.02f;
    float norm = 0;
    for (uint32_t j = 0; j + 1 < dim; j++) {
      v[i * dim + j] = g(rng);
      norm += v[i * dim + j] * v[i * dim + j];
    }
    norm = std::sqrt(norm);
    for (uint32_t j = 0; j + 1 < dim; j++) v[i * dim + j] *= length / norm;
    v[i * dim + dim - 1] = std::sqrt(1 - length * length);
  }
  return v;
}

// |data| with its rows scaled to lengths within 10% of 1, a spread PiPNN takes by inner product.
std::vector<float> LengthsAround1(std::vector<float> data, uint32_t dim) {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> lengths(0.9f, 1.1f);
  faiss::fvec_renorm_L2(dim, data.size() / dim, data.data());
  for (size_t i = 0; i < data.size(); i += dim) {
    const float length = lengths(rng);
    for (uint32_t j = 0; j < dim; j++) data[i + j] *= length;
  }
  return data;
}

// Rows a third of which are twice as long as the others.
std::vector<float> UnevenLengths(size_t n, uint32_t dim, int seed) {
  auto data = LengthsAround1(ClusteredVectors(n, dim, seed), dim);
  for (size_t i = 0; i < n; i += 3) {
    for (uint32_t j = 0; j < dim; j++) data[i * dim + j] *= 2.0f;
  }
  return data;
}

// n / times different rows, each that many times.
std::vector<float> RepeatedVectors(size_t n, uint32_t dim, int seed, size_t times) {
  std::vector<float> v = ClusteredVectors(n, dim, seed);
  for (size_t i = n / times; i < n; i++) std::copy_n(&v[(i % (n / times)) * dim], dim, &v[i * dim]);
  return v;
}

// 20 clusters, each far tighter than the gaps between them: islands for a graph of nearest rows.
std::vector<float> IslandVectors(size_t n, uint32_t dim, int seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> centers(20 * dim);
  for (auto& c : centers) c = g(rng);
  std::vector<float> v(n * dim);
  for (size_t i = 0; i < n; i++) {
    for (uint32_t j = 0; j < dim; j++)
      v[i * dim + j] = centers[(i % 20) * dim + j] + 1e-3f * g(rng);
  }
  return v;
}

double Seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::string TempPath(const std::string& tag) {
  std::string t = "/tmp/tenann_hnsw_pipnn_" + tag + "_XXXXXX";
  std::vector<char> buf(t.begin(), t.end());
  buf.push_back('\0');
  int fd = mkstemp(buf.data());
  EXPECT_NE(fd, -1);
  close(fd);
  return buf.data();
}

std::string ReadFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

ArraySeqView View(const std::vector<float>& data, size_t from, size_t rows, uint32_t dim) {
  return ArraySeqView{
      .data = reinterpret_cast<uint8_t*>(const_cast<float*>(data.data() + from * dim)),
      .dim = dim,
      .size = static_cast<uint32_t>(rows),
      .elem_type = PrimitiveType::kFloatType};
}

faiss::IndexHNSW* Hnsw(IndexBuilder* builder) {
  auto [id_map, transform, hnsw] =
      faiss_util::UnpackHnswMutable(static_cast<faiss::Index*>(builder->index_ref()->index_raw()));
  return hnsw;
}

// Adds rows [from, to) the way StarRocks does: batches of 1000 with row ids and null flags.
void AddRows(IndexBuilder* builder, const std::vector<float>& data, uint32_t dim, size_t from,
             size_t to) {
  const size_t batch = 1000;
  std::vector<int64_t> ids(batch);
  std::vector<uint8_t> no_nulls(batch, 0);
  for (size_t off = from; off < to; off += batch) {
    const size_t m = std::min(batch, to - off);
    std::iota(ids.begin(), ids.begin() + m, static_cast<int64_t>(off));
    builder->Add({View(data, off, m, dim)}, ids.data(), no_nulls.data());
  }
}

// Builds and writes an index over all of |data|; returns what the builder reports about its graph.
GraphBuildInfo Build(const IndexMeta& meta, const std::vector<float>& data, uint32_t dim,
                     size_t flush_rows, const std::string& path) {
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->SetFlushThresholdRows(flush_rows);
  builder->EnableCustomRowId();
  builder->Open(path);
  AddRows(builder.get(), data, dim, 0, data.size() / dim);
  builder->Flush();
  const GraphBuildInfo info = builder->graph_build_info();
  builder->Close();
  return info;
}

// Exact top-k row ids by the index's metric.
std::vector<int64_t> ExactTopK(std::vector<float> base, std::vector<float> queries, uint32_t dim,
                               size_t k, MetricType metric) {
  const size_t n = base.size() / dim, nq = queries.size() / dim;
  if (metric == MetricType::kCosineSimilarity) {
    faiss::fvec_renorm_L2(dim, n, base.data());
    faiss::fvec_renorm_L2(dim, nq, queries.data());
  }
  faiss::IndexFlat flat(
      dim, metric == MetricType::kInnerProduct ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
  flat.add(n, base.data());
  std::vector<float> dist(nq * k);
  std::vector<int64_t> out(nq * k);
  flat.search(nq, queries.data(), k, dist.data(), out.data());
  return out;
}

struct OmpThreads {
  explicit OmpThreads(int n) : saved(omp_get_max_threads()) { omp_set_num_threads(n); }
  ~OmpThreads() { omp_set_num_threads(saved); }
  int saved;
};

struct ForcedKernels {
  explicit ForcedKernels(const char* level) { pipnn::ForceKernelLevelForTest(level); }
  ~ForcedKernels() { pipnn::ForceKernelLevelForTest(nullptr); }
};

}  // namespace

class FaissHnswPipnnBuilderTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (pipnn::BestKernels() == nullptr) GTEST_SKIP() << "this CPU has no PiPNN kernels";
  }

  // Recall@k of the written index through the searcher StarRocks uses.
  static float Recall(const IndexMeta& meta, const std::string& path,
                      const std::vector<float>& queries, uint32_t dim, size_t k,
                      const std::vector<int64_t>& truth, int ef_search = 64) {
    auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
    searcher->ReadIndex(path);
    searcher->SetSearchParamItem("efSearch", ef_search);
    const size_t nq = queries.size() / dim;
    std::vector<int64_t> ids(k);
    size_t hit = 0;
    for (size_t i = 0; i < nq; i++) {
      auto qv = PrimitiveSeqView{
          .data = reinterpret_cast<uint8_t*>(const_cast<float*>(queries.data() + i * dim)),
          .size = dim,
          .elem_type = PrimitiveType::kFloatType};
      searcher->AnnSearch(qv, k, ids.data());
      for (int64_t id : ids) {
        hit += std::count(truth.begin() + i * k, truth.begin() + (i + 1) * k, id);
      }
    }
    return static_cast<float>(hit) / (nq * k);
  }
};

// Every storage and metric PiPNN applies to, over more rows than the flush threshold: the graph is
// built once at Flush(), the file is the HNSW file insertion writes (same size, same levels), and
// through the searcher it finds what the exact search finds, as well as the inserted graph does.
TEST_F(FaissHnswPipnnBuilderTest, BuildsEveryStorageAndMetricInOneBatch) {
  const uint32_t dim = 32;
  const size_t n = 12000, nq = 200, flush = 5000;
  const auto clustered = ClusteredVectors(n + nq, dim, 11);
  const PipnnOptions pipnn;

  struct Case {
    MetricType metric;
    const char* cosine_backend;
  };
  for (const Case& c :
       {Case{MetricType::kL2Distance, "l2"}, Case{MetricType::kCosineSimilarity, "l2"},
        Case{MetricType::kCosineSimilarity, "inner_product"},
        Case{MetricType::kInnerProduct, "l2"}}) {
    const bool inner_product = c.metric == MetricType::kInnerProduct;
    auto all = inner_product ? LengthsAround1(clustered, dim) : clustered;
    const std::vector<float> queries(all.begin() + n * dim, all.end());
    all.resize(n * dim);
    const auto truth = ExactTopK(all, queries, dim, 10, c.metric);
    for (int quantizer : {kFlat, kSQ8, kSQ4, kPQ}) {
      SCOPED_TRACE("metric " + std::to_string(c.metric) + " backend " + c.cosine_backend +
                   " quantizer " + std::to_string(quantizer));
      const auto batch_meta = MakeMeta(dim, c.metric, quantizer, &pipnn, c.cosine_backend);
      const auto insert_meta = MakeMeta(dim, c.metric, quantizer, nullptr, c.cosine_backend);
      const auto batch_path = TempPath("batch"), insert_path = TempPath("insert");

      const GraphBuildInfo info = Build(batch_meta, all, dim, flush, batch_path);
      EXPECT_EQ(info.method, Method::kPipnn) << info.ToString();
      EXPECT_TRUE(info.pipnn_requested);
      EXPECT_EQ(info.pipnn_skip, Skip::kNone);
      EXPECT_EQ(info.rows, static_cast<int64_t>(n));
      EXPECT_EQ(info.fanout, 48);
      EXPECT_EQ(info.candidates, 48);
      EXPECT_STREQ(info.kernel, pipnn::BestKernels()->name);
      EXPECT_NEAR(info.length_spread, inner_product ? 0.058 : 0, 0.003);
      EXPECT_GT(info.blocks_per_row, 24.0);
      EXPECT_LE(info.blocks_per_row, 48.0);
      EXPECT_GT(info.build_seconds, 0.0);
      EXPECT_GE(info.build_seconds, info.encode_seconds + info.blocks_seconds + info.prune_seconds);
      EXPECT_NE(info.ToString().find("graph_build=pipnn"), std::string::npos) << info.ToString();

      const GraphBuildInfo inserted = Build(insert_meta, all, dim, flush, insert_path);
      EXPECT_EQ(inserted.method, Method::kInsertion);
      EXPECT_FALSE(inserted.pipnn_requested);
      EXPECT_EQ(inserted.pipnn_skip, Skip::kNone);

      // The same file layout: the levels, and so the size of every table, are those of insertion.
      EXPECT_EQ(ReadFile(batch_path).size(), ReadFile(insert_path).size());

      const float recall = Recall(batch_meta, batch_path, queries, dim, 10, truth);
      const float inserted_recall = Recall(insert_meta, insert_path, queries, dim, 10, truth);
      EXPECT_GT(recall, inserted_recall - 0.03f) << "insertion " << inserted_recall;
      // PQ and 4-bit codes rank these rows too coarsely for an absolute bar.
      if (quantizer == kFlat || quantizer == kSQ8) EXPECT_GT(recall, 0.93f);
      std::remove(batch_path.c_str());
      std::remove(insert_path.c_str());
    }
  }
}

// While PiPNN is pending no row joins the graph before Flush(), however many are added; without
// the options the graph grows at every flush threshold, as it always did.
TEST_F(FaissHnswPipnnBuilderTest, RowsWaitForFlushOnlyWhenPipnnIsRequested) {
  const uint32_t dim = 16;
  const size_t n = 9000, flush = 2000;
  const auto data = ClusteredVectors(n, dim, 12);
  const PipnnOptions pipnn;
  for (bool requested : {true, false}) {
    const auto meta = MakeMeta(dim, MetricType::kL2Distance, kFlat, requested ? &pipnn : nullptr);
    const auto path = TempPath("wait");
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->SetFlushThresholdRows(flush);
    builder->EnableCustomRowId();
    builder->Open(path);
    EXPECT_EQ(builder->graph_build_info().pipnn_requested, requested);
    AddRows(builder.get(), data, dim, 0, n);
    EXPECT_EQ(Hnsw(builder.get())->ntotal, requested ? 0 : 8000);
    EXPECT_EQ(Hnsw(builder.get())->hnsw.levels.size(), requested ? 0u : 8000u);
    builder->Flush();
    EXPECT_EQ(Hnsw(builder.get())->ntotal, static_cast<faiss::idx_t>(n));
    EXPECT_EQ(builder->graph_build_info().method, requested ? Method::kPipnn : Method::kInsertion);
    EXPECT_EQ(builder->graph_build_info().rows, requested ? 9000 : 1000);
    builder->Close();
    std::remove(path.c_str());
  }
}

// Without the options nothing about the batches changes. All staged rows are one batch at Flush(),
// also when the threshold was lowered after they were added; and a Flush() that finds every row
// built by Add() already still reports the graph as inserted.
TEST_F(FaissHnswPipnnBuilderTest, WithoutTheOptionsFlushBuildsOneBatchAsBefore) {
  OmpThreads one(1);
  const uint32_t dim = 16;
  const size_t n = 4000;
  const auto data = ClusteredVectors(n, dim, 24);
  const auto meta = MakeMeta(dim, MetricType::kL2Distance, kFlat, nullptr);
  std::string files[2];
  for (int lowered = 0; lowered < 2; lowered++) {
    const auto path = TempPath("lowered");
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->SetFlushThresholdRows(5000);
    builder->EnableCustomRowId();
    builder->Open(path);
    AddRows(builder.get(), data, dim, 0, n);
    if (lowered) builder->SetFlushThresholdRows(1000);
    builder->Flush();
    EXPECT_EQ(builder->graph_build_info().method, Method::kInsertion);
    EXPECT_EQ(builder->graph_build_info().rows, 4000);
    builder->Close();
    files[lowered] = ReadFile(path);
    std::remove(path.c_str());
  }
  EXPECT_TRUE(files[0] == files[1]) << "the lowered threshold split the rows staged before it";

  const auto path = TempPath("multiple");
  const GraphBuildInfo info = Build(meta, data, dim, 2000, path);
  EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
  EXPECT_EQ(info.rows, 0);
  std::remove(path.c_str());
}

// The same rows and options give the same file with 1 and with 8 threads.
TEST_F(FaissHnswPipnnBuilderTest, SameFileWhateverTheThreadCount) {
  const uint32_t dim = 24;
  const size_t n = 10000;
  auto data = ClusteredVectors(n, dim, 13);
  // Some repeated rows, zero rows among them.
  for (size_t i = 500; i < n; i += 211) std::copy_n(&data[(i - 300) * dim], dim, &data[i * dim]);
  std::fill(data.begin() + 7000 * dim, data.begin() + 7040 * dim, 0.f);
  const PipnnOptions pipnn{48, 30, -1};
  auto even = LengthsAround1(data, dim);  // zero rows stay zero
  for (size_t i = 500; i < n; i += 211) std::copy_n(&even[(i - 300) * dim], dim, &even[i * dim]);
  for (MetricType metric :
       {MetricType::kL2Distance, MetricType::kCosineSimilarity, MetricType::kInnerProduct}) {
    const auto& rows = metric == MetricType::kInnerProduct ? even : data;
    for (int quantizer : {kFlat, kSQ8}) {
      SCOPED_TRACE("metric " + std::to_string(metric) + " quantizer " + std::to_string(quantizer));
      const auto meta = MakeMeta(dim, metric, quantizer, &pipnn, "inner_product");
      std::string files[2];
      int i = 0;
      for (int threads : {1, 8}) {
        OmpThreads omp(threads);
        const auto path = TempPath("threads");
        const GraphBuildInfo info = Build(meta, rows, dim, 4000, path);
        ASSERT_EQ(info.method, Method::kPipnn) << info.ToString();
        EXPECT_GT(info.repeated_rows, 40);
        files[i++] = ReadFile(path);
        std::remove(path.c_str());
      }
      ASSERT_GT(files[0].size(), n * 16);
      EXPECT_TRUE(files[0] == files[1]) << "the files differ";
    }
  }
}

// Too few rows is only known at Flush(), after the rows were held back past the flush threshold.
// They then go in as the batches Add() would have built: with one thread, where insertion is
// deterministic, the file is byte for byte the one a build without the options writes.
TEST_F(FaissHnswPipnnBuilderTest, TooFewRowsBuildTheGraphInsertionBuilds) {
  OmpThreads one(1);
  const uint32_t dim = 24;
  const size_t flush = 2500;
  struct Case {
    size_t n;
    PipnnOptions pipnn;
  };
  // Under the builder's own floor of 4096 rows, and under the caller's pipnn_min_rows.
  for (const Case& c :
       {Case{3999, PipnnOptions{48, 48, -1}}, Case{9000, PipnnOptions{48, 48, 9001}},
        Case{5000, PipnnOptions{48, 48, 0}}}) {
    const auto data = ClusteredVectors(c.n, dim, 14);
    for (MetricType metric : {MetricType::kL2Distance, MetricType::kCosineSimilarity}) {
      for (int quantizer : {kFlat, kSQ8, kPQ}) {
        SCOPED_TRACE("n " + std::to_string(c.n) + " metric " + std::to_string(metric) +
                     " quantizer " + std::to_string(quantizer));
        const auto requested_path = TempPath("few"), plain_path = TempPath("plain");
        const GraphBuildInfo info =
            Build(MakeMeta(dim, metric, quantizer, &c.pipnn), data, dim, flush, requested_path);
        Build(MakeMeta(dim, metric, quantizer, nullptr), data, dim, flush, plain_path);
        if (c.n == 5000) {
          // pipnn_min_rows 0 leaves the builder's floor, which 5000 rows are over.
          EXPECT_EQ(info.method, Method::kPipnn) << info.ToString();
        } else {
          EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
          EXPECT_TRUE(info.pipnn_requested);
          EXPECT_EQ(info.pipnn_skip, Skip::kTooFewRows);
          EXPECT_EQ(info.rows, static_cast<int64_t>(c.n));
          EXPECT_NE(info.ToString().find("pipnn_skip=too_few_rows"), std::string::npos);
          EXPECT_TRUE(ReadFile(requested_path) == ReadFile(plain_path)) << "the files differ";
        }
        std::remove(requested_path.c_str());
        std::remove(plain_path.c_str());
      }
    }
  }
}

// What rules PiPNN out when the builder is opened leaves the build exactly as it is without the
// options: rows join the graph at every flush threshold, and the file is the same.
TEST_F(FaissHnswPipnnBuilderTest, CpuAndDimensionFallBackAtOpen) {
  OmpThreads one(1);
  const PipnnOptions pipnn;
  struct Case {
    const char* what;
    MetricType metric;
    uint32_t dim;
    size_t n;
    const char* kernels;  // forced, or nullptr
    Skip skip;
  };
  for (const Case& c :
       {Case{"no AVX2, inner product", MetricType::kInnerProduct, 24, 6000, "none", Skip::kCpu},
        Case{"no AVX2", MetricType::kL2Distance, 24, 6000, "none", Skip::kCpu},
        Case{"no AVX2, cosine", MetricType::kCosineSimilarity, 24, 6000, "none", Skip::kCpu},
        Case{"too many dimensions", MetricType::kL2Distance, 32769, 40, nullptr, Skip::kStorage}}) {
    SCOPED_TRACE(c.what);
    std::unique_ptr<ForcedKernels> forced;
    if (c.kernels != nullptr) forced = std::make_unique<ForcedKernels>(c.kernels);
    const auto data = ClusteredVectors(c.n, c.dim, 15);
    const size_t flush = c.n / 3 + 1;
    for (int quantizer : {kFlat, kSQ8}) {
      const auto meta = MakeMeta(c.dim, c.metric, quantizer, &pipnn);
      const auto requested_path = TempPath("open"), plain_path = TempPath("plain");
      {
        auto builder = IndexFactory::CreateBuilderFromMeta(meta);
        builder->SetFlushThresholdRows(flush);
        builder->EnableCustomRowId();
        builder->Open(requested_path);
        EXPECT_EQ(builder->graph_build_info().pipnn_skip, c.skip);
        AddRows(builder.get(), data, c.dim, 0, c.n);
        // Flat rows are in the graph by now, two thresholds' worth; SQ rows wait for Flush() as
        // ever.
        EXPECT_EQ(Hnsw(builder.get())->ntotal,
                  static_cast<faiss::idx_t>(quantizer == kFlat ? 2 * flush : 0));
        builder->Flush();
        const GraphBuildInfo info = builder->graph_build_info();
        EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
        EXPECT_TRUE(info.pipnn_requested);
        EXPECT_EQ(info.pipnn_skip, c.skip) << info.ToString();
        builder->Close();
      }
      Build(MakeMeta(c.dim, c.metric, quantizer, nullptr), data, c.dim, flush, plain_path);
      EXPECT_TRUE(ReadFile(requested_path) == ReadFile(plain_path)) << "the files differ";
      std::remove(requested_path.c_str());
      std::remove(plain_path.c_str());
    }
  }
}

// Rows a batch build is no good for, found in the middle of Flush(): rows the codes can't tell
// apart, found from the codes before a block is built; inner product rows of uneven lengths, found
// before they are encoded; and rows whose batch graph leaves most of them out of reach, found
// before the repair would link them one at a time; and rows repeated more often than the batch
// build links copies of one. Either way the graph is built by insertion, in the batches Add() would
// have built and with the storage's own 8-bit distances: with one thread the file is byte for byte
// that of a build without the options, and the time is that build's plus a part of it, not a
// multiple.
TEST_F(FaissHnswPipnnBuilderTest, RowsABatchBuildIsNoGoodForEndInInsertion) {
  OmpThreads one(1);
  const size_t n = 12000, flush = 5000;
  const PipnnOptions pipnn;
  struct Case {
    const char* what;
    uint32_t dim;
    std::vector<float> data;
    MetricType metric;
    Skip skip;
  };
  const Case cases[] = {
      {"rows of very uneven lengths, cosine", 65, UnevenLengthRows(n, 65, 21),
       MetricType::kCosineSimilarity, Skip::kCoarseCodes},
      {"rows of very uneven lengths, L2", 65, UnevenLengthRows(n, 65, 21), MetricType::kL2Distance,
       Skip::kCoarseCodes},
      {"rows of very uneven lengths, inner product", 65, UnevenLengths(n, 65, 23),
       MetricType::kInnerProduct, Skip::kUnevenLengths},
      {"islands", 24, IslandVectors(n, 24, 22), MetricType::kL2Distance, Skip::kUnreachedRows},
      {"every row 20 times", 24, RepeatedVectors(n, 24, 24, 20), MetricType::kL2Distance,
       Skip::kRepeatedRows},
  };
  for (const Case& c : cases) {
    for (int quantizer : {kFlat, kSQ8}) {
      SCOPED_TRACE(std::string(c.what) + " quantizer " + std::to_string(quantizer));
      const auto meta = MakeMeta(c.dim, c.metric, quantizer, &pipnn);
      const auto requested_path = TempPath("guard"), plain_path = TempPath("plain");
      double t0 = Seconds();
      const GraphBuildInfo info = Build(meta, c.data, c.dim, flush, requested_path);
      const double requested_s = Seconds() - t0;
      t0 = Seconds();
      Build(MakeMeta(c.dim, c.metric, quantizer, nullptr), c.data, c.dim, flush, plain_path);
      const double plain_s = Seconds() - t0;

      EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
      EXPECT_EQ(info.pipnn_skip, c.skip) << info.ToString();
      EXPECT_EQ(info.rows, static_cast<int64_t>(n));
      EXPECT_EQ(info.repaired_rows, 0) << "no row is linked one at a time";
      if (c.skip == Skip::kUnevenLengths) {
        EXPECT_GT(info.length_spread, 0.2) << info.ToString();
        EXPECT_EQ(info.median_pair_steps, 0.0) << "given up before the rows are encoded";
        EXPECT_EQ(info.blocks_per_row, 0.0) << info.ToString();
      } else if (c.skip == Skip::kRepeatedRows) {
        EXPECT_EQ(info.repeated_rows, static_cast<int64_t>(n / 20 * 19)) << info.ToString();
        EXPECT_EQ(info.left_out_rows, static_cast<int64_t>(n / 20 * 9)) << info.ToString();
        EXPECT_EQ(info.blocks_per_row, 0.0) << info.ToString();
      } else if (c.skip == Skip::kCoarseCodes) {
        EXPECT_GT(info.median_pair_steps, 0.0);
        EXPECT_LT(info.median_pair_steps, 32.0) << info.ToString();
        EXPECT_EQ(info.blocks_seconds, 0.0) << "given up before the first block";
        EXPECT_EQ(info.blocks_per_row, 0.0) << info.ToString();
      } else {
        EXPECT_GT(info.median_pair_steps, 32.0) << info.ToString();
        EXPECT_GT(info.unreached_rows, static_cast<int64_t>(n / 64)) << info.ToString();
      }
      EXPECT_NE(
          info.ToString().find(std::string("pipnn_skip=") + GraphBuildInfo::PipnnSkipName(c.skip)),
          std::string::npos)
          << info.ToString();
      // No row was linked one at a time (above), so the time is that of the insertion build plus
      // at most one batch attempt. The bound is wide: other work on the machine must not fail it.
      EXPECT_LT(requested_s, 10 * plain_s + 60) << "plain " << plain_s;

      // The index is the one insertion builds, and the searcher reads it.
      EXPECT_TRUE(ReadFile(requested_path) == ReadFile(plain_path)) << "the files differ";
      const std::vector<float> queries(c.data.begin(), c.data.begin() + 50 * c.dim);
      const auto truth = ExactTopK(c.data, queries, c.dim, 1, c.metric);
      auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
      searcher->ReadIndex(requested_path);
      searcher->SetSearchParamItem("efSearch", 64);
      for (size_t i = 0; i < 50; i++) {
        int64_t ids[10];
        auto qv = PrimitiveSeqView{
            .data = reinterpret_cast<uint8_t*>(const_cast<float*>(queries.data() + i * c.dim)),
            .size = c.dim,
            .elem_type = PrimitiveType::kFloatType};
        searcher->AnnSearch(qv, 10, ids);
        for (int64_t id : ids) ASSERT_TRUE(id >= 0 && id < static_cast<int64_t>(n));
      }
      std::remove(requested_path.c_str());
      std::remove(plain_path.c_str());
    }
  }
}

// Rows PiPNN can't encode are found out in the middle of Flush(): the graph is built by insertion
// instead, the index is whole, and rows that can be found are found.
TEST_F(FaissHnswPipnnBuilderTest, UnencodableRowsFallBackInsideFlush) {
  const uint32_t dim = 24;
  const size_t n = 6000, nq = 100;
  const PipnnOptions pipnn;
  auto all = ClusteredVectors(n + nq, dim, 16);
  const std::vector<float> queries(all.begin() + n * dim, all.end());
  all.resize(n * dim);

  // One value that is not a number. The row it is in can't be searched for; the others can.
  for (MetricType metric : {MetricType::kL2Distance, MetricType::kCosineSimilarity}) {
    for (int quantizer : {kFlat, kSQ8}) {
      SCOPED_TRACE("metric " + std::to_string(metric) + " quantizer " + std::to_string(quantizer));
      auto data = all;
      auto clean = all;
      data[1234 * dim + 5] = std::numeric_limits<float>::quiet_NaN();
      std::fill(clean.begin() + 1234 * dim, clean.begin() + 1235 * dim,
                1e6f);  // out of everyone's way
      const auto meta = MakeMeta(dim, metric, quantizer, &pipnn);
      const auto path = TempPath("nan");
      const GraphBuildInfo info = Build(meta, data, dim, 2500, path);
      EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
      EXPECT_EQ(info.pipnn_skip, Skip::kUnencodableRows);
      EXPECT_EQ(info.rows, static_cast<int64_t>(n));
      if (quantizer == kFlat) {
        const auto truth = ExactTopK(clean, queries, dim, 10, metric);
        EXPECT_GT(Recall(meta, path, queries, dim, 10, truth), 0.9f);
      }
      std::remove(path.c_str());
    }
  }

  // The same row over and over, the zero vectors of an unset cosine column: nothing to link.
  const std::vector<float> zeros(n * dim, 0.f);
  const auto meta = MakeMeta(dim, MetricType::kCosineSimilarity, kFlat, &pipnn);
  const auto path = TempPath("zeros");
  const GraphBuildInfo info = Build(meta, zeros, dim, 2500, path);
  EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
  EXPECT_EQ(info.pipnn_skip, Skip::kUnencodableRows);
  std::remove(path.c_str());
}

// Rows added after the first Flush() are inserted into the graph PiPNN built, as into any HNSW.
TEST_F(FaissHnswPipnnBuilderTest, RowsAfterTheFirstFlushAreInserted) {
  const uint32_t dim = 24;
  const size_t n = 8000, later = 1500, nq = 200;
  auto all = ClusteredVectors(n + later + nq, dim, 17);
  const std::vector<float> queries(all.begin() + (n + later) * dim, all.end());
  all.resize((n + later) * dim);
  const PipnnOptions pipnn;
  for (int quantizer : {kFlat, kSQ8, kPQ}) {
    SCOPED_TRACE("quantizer " + std::to_string(quantizer));
    const auto meta = MakeMeta(dim, MetricType::kL2Distance, quantizer, &pipnn);
    const auto path = TempPath("later");
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->SetFlushThresholdRows(3000);
    builder->EnableCustomRowId();
    builder->Open(path);
    AddRows(builder.get(), all, dim, 0, n);
    builder->Flush();
    EXPECT_EQ(builder->graph_build_info().method, Method::kPipnn);
    AddRows(builder.get(), all, dim, n, n + later);
    builder->Flush();
    const GraphBuildInfo info = builder->graph_build_info();
    EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
    EXPECT_EQ(info.pipnn_skip, Skip::kNotFirstBuild);
    EXPECT_EQ(Hnsw(builder.get())->ntotal, static_cast<faiss::idx_t>(n + later));
    builder->Close();
    if (quantizer != kPQ) {
      const auto truth = ExactTopK(all, queries, dim, 10, MetricType::kL2Distance);
      EXPECT_GT(Recall(meta, path, queries, dim, 10, truth), 0.9f);
    }
    std::remove(path.c_str());
  }
}

// PiPNN is asked for by giving both options above 0; values beyond their range are brought into
// it, not refused. A fanout of 3000 is 255: a row is in 255 blocks at most, not in 1000.
TEST_F(FaissHnswPipnnBuilderTest, OptionsAreRoundedAndClamped) {
  const uint32_t dim = 8;
  const size_t n = 4096;
  const auto data = ClusteredVectors(n, dim, 18);
  struct Case {
    int fanout, candidates, used_fanout, used_candidates;
  };
  for (const Case& c :
       {Case{47, 300, 48, 255}, Case{50, 48, 51, 48}, Case{1, 48, 3, 48}, Case{254, 48, 255, 48},
        Case{3000, 48, 255, 48}, Case{std::numeric_limits<int>::max(), 1, 255, 1}}) {
    SCOPED_TRACE(std::to_string(c.fanout) + " / " + std::to_string(c.candidates));
    const PipnnOptions pipnn{c.fanout, c.candidates, -1};
    const auto path = TempPath("options");
    const GraphBuildInfo info =
        Build(MakeMeta(dim, MetricType::kL2Distance, kFlat, &pipnn), data, dim, 1000, path);
    EXPECT_TRUE(info.pipnn_requested);
    EXPECT_EQ(info.fanout, c.used_fanout);
    EXPECT_EQ(info.candidates, c.used_candidates);
    EXPECT_LE(info.blocks_per_row, c.used_fanout) << info.ToString();
    // In range is not the same as good: with a third of a block per row, or a pool of one
    // candidate, the batch graph leaves most rows out of reach and the builder inserts them.
    if (c.used_fanout >= 48 && c.used_candidates >= 48) {
      EXPECT_EQ(info.method, Method::kPipnn) << info.ToString();
    } else {
      EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
      EXPECT_EQ(info.pipnn_skip, Skip::kUnreachedRows) << info.ToString();
    }
    std::remove(path.c_str());
  }

  // One of the two alone asks for nothing, and neither does a value that is not above 0.
  struct Unrequested {
    const char* what;
    int fanout, candidates;  // 0 here: not given
  };
  for (const Unrequested& u :
       {Unrequested{"fanout alone", 48, 0}, Unrequested{"candidates alone", 0, 48},
        Unrequested{"fanout 0", -1, 48}, Unrequested{"candidates 0", 48, -1},
        Unrequested{"both negative", -9, -9}}) {
    SCOPED_TRACE(u.what);
    auto meta = MakeMeta(dim, MetricType::kL2Distance, kFlat, nullptr);
    // -1 stands for a given 0, -9 for itself.
    if (u.fanout != 0) meta.index_writer_options()["pipnn_fanout"] = u.fanout == -1 ? 0 : u.fanout;
    if (u.candidates != 0) {
      meta.index_writer_options()["pipnn_candidates"] = u.candidates == -1 ? 0 : u.candidates;
    }
    meta.index_writer_options()["pipnn_min_rows"] = 100;
    const auto path = TempPath("unrequested");
    const GraphBuildInfo info = Build(meta, data, dim, 1000, path);
    EXPECT_EQ(info.method, Method::kInsertion) << info.ToString();
    EXPECT_FALSE(info.pipnn_requested);
    EXPECT_EQ(info.pipnn_skip, Skip::kNone);
    EXPECT_EQ(info.fanout, 0);
    std::remove(path.c_str());
  }
}

// Out of memory in the batch build, at the first allocations of Flush() or deep inside the build
// on any thread, is not an error of the index: Flush() returns, the graph is built by insertion,
// and the build info says why. The BE catches tenann::Error around Flush() and nothing else.
TEST_F(FaissHnswPipnnBuilderTest, NoMemoryForTheBatchBuildEndsInInsertion) {
  OmpThreads four(4);
  const uint32_t dim = 24;
  const size_t n = 6000, nq = 100;
  auto all = ClusteredVectors(n + nq, dim, 23);
  const std::vector<float> queries(all.begin() + n * dim, all.end());
  all.resize(n * dim);
  const PipnnOptions pipnn{48, 24, -1};

  // The allocations of the batch build itself, to keep the failing one inside it: past it the
  // failure would hit the insertion build or the write, which are not what is tested here.
  faiss::HNSW graph(16);
  pipnn::HnswPipnnStats stats;
  AllocFailureInjector::Arm(0);
  ASSERT_EQ(
      pipnn::BuildHnswGraph(*pipnn::BestKernels(), all.data(), n, dim, {48, 24, 4}, &graph, &stats),
      pipnn::HnswPipnnResult::kBuilt);
  const long allocations = AllocFailureInjector::Disarm();
  ASSERT_GT(allocations, 200);

  std::vector<long> fail_at;
  for (long k = 1; k <= 16; k++) fail_at.push_back(k);
  for (int tenth = 1; tenth <= 8; tenth++) fail_at.push_back(allocations * tenth / 10);
  for (MetricType metric : {MetricType::kL2Distance, MetricType::kCosineSimilarity}) {
    for (int quantizer : {kFlat, kSQ8}) {
      const auto meta = MakeMeta(dim, metric, quantizer, &pipnn);
      const auto path = TempPath("nomem");
      size_t fell_back = 0;
      for (long k : fail_at) {
        // Every one of them for flat L2; a few of the first for the other three.
        const bool flat_l2 = metric == MetricType::kL2Distance && quantizer == kFlat;
        if (!flat_l2 && (k > 16 || k % 4 != 1)) continue;
        SCOPED_TRACE("metric " + std::to_string(metric) + " quantizer " +
                     std::to_string(quantizer) + " allocation " + std::to_string(k));
        auto builder = IndexFactory::CreateBuilderFromMeta(meta);
        builder->SetFlushThresholdRows(2500);
        builder->EnableCustomRowId();
        builder->Open(path);
        AddRows(builder.get(), all, dim, 0, n);
        AllocFailureInjector::Arm(k);
        EXPECT_NO_THROW(builder->Flush());
        AllocFailureInjector::Disarm();
        ASSERT_TRUE(AllocFailureInjector::fired());
        const GraphBuildInfo info = builder->graph_build_info();
        if (info.method == Method::kInsertion) {
          EXPECT_EQ(info.pipnn_skip, Skip::kNoMemory) << info.ToString();
          fell_back++;
        } else {
          // An allocation the build can do without (the scratch buffer of a sort).
          EXPECT_EQ(info.method, Method::kPipnn) << info.ToString();
        }
        EXPECT_EQ(info.rows, static_cast<int64_t>(n));
        EXPECT_EQ(Hnsw(builder.get())->ntotal, static_cast<faiss::idx_t>(n));
        EXPECT_EQ(Hnsw(builder.get())->hnsw.levels.size(), n);
        builder->Close();
      }
      EXPECT_GE(fell_back, 3u) << "the first allocations of Flush() are the batch build's own";
      if (quantizer == kFlat) {
        const auto truth = ExactTopK(all, queries, dim, 10, metric);
        EXPECT_GT(Recall(meta, path, queries, dim, 10, truth), 0.9f);
      }
      std::remove(path.c_str());
    }
  }
}

// Out of memory once the graph is built, while the rows are encoded and written: Flush() may throw
// then, but the builder must still be safe to destroy, with one owner for the storage it was
// putting in place. (Out of memory inside an insertion build ends the process: faiss inserts in a
// parallel region.)
TEST_F(FaissHnswPipnnBuilderTest, NoMemoryAfterTheGraphLeavesTheBuilderSafeToDestroy) {
  OmpThreads one(1);
  const uint32_t dim = 8;
  const size_t n = 4200;
  const auto data = ClusteredVectors(n, dim, 23);
  const PipnnOptions pipnn{12, 10, -1};
  const auto path = TempPath("nomem_late");
  for (int quantizer : {kFlat, kSQ8}) {
    const auto meta = MakeMeta(dim, MetricType::kL2Distance, quantizer, &pipnn);
    auto flush = [&](long fail_at) {
      auto builder = IndexFactory::CreateBuilderFromMeta(meta);
      builder->EnableCustomRowId();
      builder->Open(path);
      AddRows(builder.get(), data, dim, 0, n);
      AllocFailureInjector::Arm(fail_at);
      bool threw = false;
      try {
        builder->Flush();
      } catch (const std::exception&) {
        threw = true;
      }
      const long allocations = AllocFailureInjector::Disarm();
      return std::make_pair(threw, allocations);
    };
    const long allocations = flush(0).second;
    size_t threw = 0;
    // The last of the graph's repair, which ends in insertion, and all that comes after the graph:
    // the training, the encoding, the row ids, the write.
    for (long k = allocations - 30; k <= allocations; k++) threw += flush(k).first;
    EXPECT_GT(threw, 0u) << "quantizer " << quantizer;
  }
  std::remove(path.c_str());
}

// Builders on several threads at once, as a BE flushing several segments: each builds the file it
// builds alone.
TEST_F(FaissHnswPipnnBuilderTest, BuildersRunningAtOnceBuildTheFilesTheyBuildAlone) {
  const uint32_t dim = 16;
  const size_t n = 8000;
  auto data = ClusteredVectors(n, dim, 25);
  for (size_t i = 400; i < n; i += 173) std::copy_n(&data[(i - 200) * dim], dim, &data[i * dim]);
  const PipnnOptions pipnn{48, 30, -1};
  const IndexMeta metas[] = {
      MakeMeta(dim, MetricType::kL2Distance, kFlat, &pipnn),
      MakeMeta(dim, MetricType::kCosineSimilarity, kSQ8, &pipnn, "inner_product"),
      MakeMeta(dim, MetricType::kCosineSimilarity, kFlat, &pipnn),
  };
  constexpr size_t kMetas = 3, kBuilders = 9;
  std::string alone[kMetas];
  {
    OmpThreads two(2);
    for (size_t m = 0; m < kMetas; m++) {
      const auto path = TempPath("alone");
      ASSERT_EQ(Build(metas[m], data, dim, 3000, path).method, Method::kPipnn);
      alone[m] = ReadFile(path);
      std::remove(path.c_str());
    }
  }

  std::string together[kBuilders];
  std::string errors[kBuilders];
  Method methods[kBuilders] = {};  // kNone where a build throws
  std::vector<std::thread> threads;
  for (size_t b = 0; b < kBuilders; b++) {
    threads.emplace_back([&, b] {
      try {
        omp_set_num_threads(2);  // of this thread's own parallel regions
        const auto path = TempPath("together" + std::to_string(b));
        methods[b] = Build(metas[b % kMetas], data, dim, 3000, path).method;
        together[b] = ReadFile(path);
        std::remove(path.c_str());
      } catch (const std::exception& e) {
        errors[b] = e.what();
      } catch (...) {
        errors[b] = "an exception that is not a std::exception";
      }
    });
  }
  for (auto& t : threads) t.join();
  for (size_t b = 0; b < kBuilders; b++) {
    EXPECT_EQ(errors[b], "") << "builder " << b;
    EXPECT_EQ(methods[b], Method::kPipnn) << "builder " << b;
    EXPECT_TRUE(together[b] == alone[b % kMetas]) << "builder " << b << " wrote another file";
  }
}

// The AVX2 kernels through the builder, on a machine that would pick AVX-512 VNNI.
TEST_F(FaissHnswPipnnBuilderTest, BuildsWithTheAvx2Kernels) {
  if (pipnn::KernelsFor("avx2") == nullptr) GTEST_SKIP() << "this CPU has no AVX2";
  ForcedKernels avx2("avx2");
  const uint32_t dim = 32;
  const size_t n = 12000, nq = 200;
  auto all = ClusteredVectors(n + nq, dim, 19);
  const std::vector<float> queries(all.begin() + n * dim, all.end());
  all.resize(n * dim);
  const PipnnOptions pipnn;
  for (MetricType metric : {MetricType::kL2Distance, MetricType::kCosineSimilarity}) {
    const auto truth = ExactTopK(all, queries, dim, 10, metric);
    const auto meta = MakeMeta(dim, metric, kSQ8, &pipnn, "inner_product");
    const auto path = TempPath("avx2");
    const GraphBuildInfo info = Build(meta, all, dim, 5000, path);
    EXPECT_EQ(info.method, Method::kPipnn) << info.ToString();
    EXPECT_STREQ(info.kernel, "avx2");
    EXPECT_GT(Recall(meta, path, queries, dim, 10, truth), 0.93f);
    std::remove(path.c_str());
  }
}

}  // namespace tenann
