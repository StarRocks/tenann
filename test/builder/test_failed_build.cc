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

#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "tenann/builder/index_builder.h"
#include "tenann/common/error.h"
#include "tenann/common/seq_view.h"
#include "tenann/factory/ann_searcher_factory.h"
#include "tenann/factory/index_factory.h"
#include "tenann/searcher/ann_searcher.h"
#include "tenann/store/index_meta.h"
#include "test/alloc_failure_injector.h"

namespace tenann {
namespace {

constexpr int kDim = 16;
constexpr int kRows = 1000;

IndexMeta HnswMeta(ScalarQuantizerType quantizer, MetricType metric) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.SetIndexType(IndexType::kFaissHnsw);
  meta.common_params()["dim"] = kDim;
  meta.common_params()["is_vector_normed"] = false;
  meta.common_params()["metric_type"] = metric;
  meta.index_params()["M"] = 8;
  meta.index_params()["efConstruction"] = 40;
  meta.index_params()["quantizer"] = static_cast<int>(quantizer);
  if (quantizer == ScalarQuantizerType::kPQ) {
    meta.index_params()["m_pq"] = kDim / 2;
    meta.index_params()["nbits_pq"] = 4;
  }
  meta.search_params()["efSearch"] = 100;
  meta.index_writer_options()["write_index_cache"] = false;
  meta.index_reader_options()["cache_index_file"] = false;
  return meta;
}

std::vector<float> NormalRows(float scale) {
  std::mt19937 rng(7);
  std::normal_distribution<float> dist;
  std::vector<float> rows(static_cast<size_t>(kRows) * kDim);
  for (auto& v : rows) v = dist(rng) * scale;
  return rows;
}

// Runs builds with 4 threads, so that failures come from the threads of a parallel region too.
class FailedBuildTest : public ::testing::Test {
 protected:
  void SetUp() override {
    threads_ = omp_get_max_threads();
    omp_set_num_threads(4);
    path_ = ::testing::TempDir() + "tenann_failed_build_" + std::to_string(getpid());
  }
  void TearDown() override {
    AllocFailureInjector::Disarm();
    omp_set_num_threads(threads_);
    std::remove(path_.c_str());
  }

  // Builds and writes an index; the k-th allocation after the rows are added fails (none for 0).
  // Returns the allocations counted.
  long Build(const IndexMeta& meta, std::vector<float>& rows, long k) {
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    std::vector<int64_t> ids(kRows);
    std::iota(ids.begin(), ids.end(), 0);
    builder->EnableCustomRowId();
    builder->Open(path_);
    builder->Add({ArraySeqView{.data = reinterpret_cast<uint8_t*>(rows.data()),
                               .dim = kDim,
                               .size = kRows,
                               .elem_type = PrimitiveType::kFloatType}},
                 ids.data(), nullptr);
    AllocFailureInjector::Arm(k);
    try {
      builder->Flush();
    } catch (...) {
      AllocFailureInjector::Disarm();
      throw;
    }
    const long count = AllocFailureInjector::Disarm();
    builder->Close();
    return count;
  }

  // The share of the rows whose own vector finds them.
  double FoundShare(const IndexMeta& meta, std::vector<float>& rows) {
    auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
    searcher->ReadIndex(path_);
    int found = 0, asked = 0;
    for (int i = 0; i < kRows; i += 10, asked++) {
      int64_t ids[10];
      searcher->AnnSearch({.data = reinterpret_cast<uint8_t*>(rows.data() + i * kDim),
                           .size = kDim,
                           .elem_type = PrimitiveType::kFloatType},
                          10, ids);
      found += std::count(ids, ids + 10, int64_t{i});
    }
    return static_cast<double>(found) / asked;
  }

  int threads_ = 1;
  std::string path_;
};

}  // namespace

// Wherever a build runs out of memory, also on a thread of a parallel region or with a node of the
// graph locked, it ends in an exception: the process goes on, and so does the next build.
TEST_F(FailedBuildTest, NoMemoryEndsInAnException) {
  auto rows = NormalRows(1);
  for (auto quantizer : {ScalarQuantizerType::kFlat, ScalarQuantizerType::kSQ8,
                         ScalarQuantizerType::kSQ4, ScalarQuantizerType::kPQ}) {
    for (auto metric :
         {MetricType::kL2Distance, MetricType::kCosineSimilarity, MetricType::kInnerProduct}) {
      SCOPED_TRACE(::testing::Message() << "quantizer " << static_cast<int>(quantizer) << " metric "
                                        << static_cast<int>(metric));
      const IndexMeta meta = HnswMeta(quantizer, metric);
      int thrown = 0, tried = 0;
      auto build_failing_at = [&](long k) {
        tried++;
        try {
          Build(meta, rows, k);
        } catch (const Error&) {
          thrown++;
        } catch (const std::exception&) {
          thrown++;
        }
      };
      // All over the build.
      const long total = Build(meta, rows, 0);
      for (long i = 1; i <= 30; i++) build_failing_at(total * i / 30);
      // Both ends one by one: SQ training is at the start, and at the end the storages change
      // hands. On one thread, where every build makes the same allocations.
      omp_set_num_threads(1);
      const long serial_total = Build(meta, rows, 0);
      for (long i = 0; i < 30; i++) {
        build_failing_at(1 + i * 3);
        build_failing_at(serial_total - i);
      }
      omp_set_num_threads(4);
      EXPECT_GT(thrown, tried * 3 / 4);
      Build(meta, rows, 0);
      EXPECT_GT(FoundShare(meta, rows), 0.6);
    }
  }
}

// Without memory once the graph is built: SQ and PQ leave a builder that refuses to go on, RaBitQ
// keeps the float rows until the codes are whole, so the next Flush() writes what the first would.
TEST_F(FailedBuildTest, OnlyRaBitQCanBeFlushedAgainAfterAFailedEncoding) {
  omp_set_num_threads(1);  // every Flush() makes the same allocations
  auto rows = NormalRows(1.0f);
  const ArraySeqView view{.data = reinterpret_cast<uint8_t*>(rows.data()),
                          .dim = kDim,
                          .size = kRows,
                          .elem_type = PrimitiveType::kFloatType};
  auto file = [&] {
    std::ifstream in(path_, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  for (auto quantizer :
       {ScalarQuantizerType::kSQ8, ScalarQuantizerType::kPQ, ScalarQuantizerType::kRaBitQ}) {
    const bool rabitq = quantizer == ScalarQuantizerType::kRaBitQ;
    const auto meta = HnswMeta(quantizer, MetricType::kL2Distance);
    const long total = Build(meta, rows, 0);
    const std::string whole = file();
    int failed = 0, refused = 0;
    for (long k = total - 9; k <= total; k++) {
      SCOPED_TRACE("quantizer " + std::to_string(static_cast<int>(quantizer)) + ", allocation " +
                   std::to_string(k - total));
      std::remove(path_.c_str());
      std::vector<int64_t> ids(kRows);
      std::iota(ids.begin(), ids.end(), 0);
      auto builder = IndexFactory::CreateBuilderFromMeta(meta);
      builder->EnableCustomRowId().Open(path_).Add({view}, ids.data());
      AllocFailureInjector::Arm(k);
      bool threw = false;
      try {
        builder->Flush();
      } catch (const std::exception&) {
        threw = true;
      }
      AllocFailureInjector::Disarm();
      if (!threw) continue;
      failed++;
      try {
        builder->Flush();
      } catch (const Error&) {
        refused++;
        EXPECT_THROW(builder->Add({view}, ids.data()), Error);
        continue;
      }
      EXPECT_TRUE(file() == whole);
    }
    EXPECT_GT(failed, 0);
    if (rabitq) {
      EXPECT_EQ(refused, 0);
    } else {
      EXPECT_GT(refused, 0);
    }
  }
}

// Squared distances of rows around 1e19 overflow a float, so k-means finds no nearest centroid.
TEST_F(FailedBuildTest, PqTrainingOnRowsTooLargeForFloatDistancesThrows) {
  auto rows = NormalRows(1e19f);
  for (int threads : {1, 4}) {
    omp_set_num_threads(threads);
    EXPECT_THROW(Build(HnswMeta(ScalarQuantizerType::kPQ, MetricType::kL2Distance), rows, 0),
                 Error);
  }
}

}  // namespace tenann
