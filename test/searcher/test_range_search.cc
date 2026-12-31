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

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexIVFPQ.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/utils/distances.h"
#include "gtest/gtest.h"
#include "tenann/bench/range_search_evaluator.h"
#include "tenann/common/logging.h"
#include "tenann/common/typed_seq_view.h"
#include "tenann/factory/ann_searcher_factory.h"
#include "tenann/factory/index_factory.h"
#include "tenann/index/internal/index_ivfpq.h"
#include "tenann/searcher/id_filter.h"
#include "tenann/util/random.h"
#include "tenann/util/runtime_profile_macros.h"
#include "tenann/util/threads.h"

static constexpr const int dim = 8;
static constexpr const int nb = 1000;
static constexpr const int nq = 100;
static constexpr const int verbose = VERBOSE_INFO;

using namespace tenann;

std::tuple<std::vector<float>*, std::vector<float>*> GetDataSet() {
  static auto base = RandomVectors(nb, dim, 0);
  static auto query = RandomVectors(nq, dim, 1);
  return std::make_tuple(&base, &query);
}

IndexMeta PrepareHnswMeta(MetricType metric_type) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(tenann::IndexFamily::kVectorIndex);
  meta.SetIndexType(tenann::IndexType::kFaissHnsw);
  meta.common_params()["dim"] = dim;
  meta.common_params()["is_vector_normed"] = false;
  meta.common_params()["metric_type"] = metric_type;
  meta.index_writer_options()["write_index_cache"] = true;
  return meta;
}

json PrepareHnswParams(int M, int efConstruction) {
  json index_params;
  index_params["M"] = M;
  index_params["efConstruction"] = efConstruction;
  return index_params;
}

IndexMeta PrepareIvfPqMeta(MetricType metric_type) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(tenann::IndexFamily::kVectorIndex);
  meta.SetIndexType(tenann::IndexType::kFaissIvfPq);
  meta.common_params()["dim"] = dim;
  meta.common_params()["is_vector_normed"] = false;
  meta.common_params()["metric_type"] = metric_type;
  meta.index_writer_options()["write_index_cache"] = false;
  meta.index_reader_options()["cache_index_block"] = true;
  meta.index_reader_options()["cache_index_file"] = false;
  return meta;
}

json PrepareIvfPqParams(int nlist, int M, int nbits) {
  json index_params;
  index_params["nlist"] = nlist;
  index_params["M"] = M;
  index_params["nbtis"] = nbits;
  return index_params;
}

RangeQuerySet GenQuerySet(const std::vector<float>& query_list, int64_t nq, int dim,
                          float distance_threshold, int64_t limit) {
  RangeQuerySet query_set;
  query_set.nq = nq;
  query_set.query = query_list.data();
  for (int64_t i = 0; i < nq; i++) {
    query_set.limit_list.push_back(limit);
    query_set.distance_threshold_list.push_back(distance_threshold);
  }
  return query_set;
}

std::vector<std::tuple<json, json, RangeSearchMetrics>> EvalHnsw(MetricType metric_type,
                                                                 float threshold, int64_t limit,
                                                                 const std::vector<float>& base,
                                                                 const std::vector<float>& query) {
  auto query_set = GenQuerySet(query, nq, dim, threshold, limit);

  auto meta = PrepareHnswMeta(metric_type);
  auto index_params = PrepareHnswParams(16, 200);
  SetVLogLevel(verbose);

  RangeSearchEvaluator evaluator(
      metric_type == MetricType::kL2Distance ? "range_eval_exmaple_l2" : "range_eval_exmaple_cos",
      meta, ".");
  evaluator
      .SetMetricType(metric_type)  //
      .SetDim(dim)                 //
      .SetBase(nb, base.data())    //
      .SetQuery(nq, query_set);

  std::vector<json> search_param_list = {
      {{"efSearch", 80}},   //
      {{"efSearch", 100}},  //
      {{"efSearch", 200}}   //
  };

  auto results = evaluator
                     .BuildIndexIfNotExists(index_params)  //
                     .Evaluate(search_param_list);
  return results;
}

std::vector<std::tuple<json, json, RangeSearchMetrics>> EvalIvfPq(MetricType metric_type,
                                                                  float threshold, int64_t limit,
                                                                  const std::vector<float>& base,
                                                                  const std::vector<float>& query) {
  auto query_set = GenQuerySet(query, nq, dim, threshold, limit);

  auto meta = PrepareIvfPqMeta(metric_type);
  auto index_params = PrepareIvfPqParams(8, 4, 8);
  SetVLogLevel(verbose);

  RangeSearchEvaluator evaluator(
      metric_type == MetricType::kL2Distance ? "range_eval_exmaple_l2" : "range_eval_exmaple_cos",
      meta, ".");
  evaluator
      .SetMetricType(metric_type)  //
      .SetDim(dim)                 //
      .SetBase(nb, base.data())    //
      .SetQuery(nq, query_set);
  std::vector<json> search_param_list = {
      {{"nprobe", 8}, {"range_search_confidence", 0.2}},  //
      {{"nprobe", 8}, {"range_search_confidence", 0.4}},  //
      {{"nprobe", 8}, {"range_search_confidence", 0.6}},  //
      {{"nprobe", 8}, {"range_search_confidence", 1}},    //
  };

  auto results = evaluator
                     .BuildIndexIfNotExists(index_params)  //
                     .Evaluate(search_param_list);
  return results;
}

TEST(RangeSearchTest, test_hnsw_range_search_cos_with_limit) {
  auto [p_base, p_query] = GetDataSet();
  auto& base = *p_base;
  auto& query = *p_query;

  std::cout << "======================= CosineSimlarity >= 0.8 limit 10 =======================\n";
  auto results = EvalHnsw(MetricType::kCosineSimilarity, 0.8, 10, base, query);
  for (auto& [_, __, metrics] : results) {
    EXPECT_GE(metrics.recall, 0.5);
  }
}

TEST(RangeSearchTest, test_hnsw_range_search_cos) {
  auto [p_base, p_query] = GetDataSet();
  auto& base = *p_base;
  auto& query = *p_query;

  std::cout << "======================= CosineSimlarity >= 0.8 =======================\n";
  auto results = EvalHnsw(MetricType::kCosineSimilarity, 0.8, -1, base, query);
  for (auto& [_, __, metrics] : results) {
    EXPECT_GE(metrics.recall, 0.5);
  }
}

TEST(RangeSearchTest, test_hnsw_range_search_l2_with_limit) {
  auto [p_base, p_query] = GetDataSet();
  auto& base = *p_base;
  auto& query = *p_query;

  std::cout << "======================= l2_distance <= 1 limit 10 =======================\n";
  auto results = EvalHnsw(MetricType::kL2Distance, 1, 10, base, query);
  for (auto& [_, __, metrics] : results) {
    EXPECT_GE(metrics.recall, 0.5);
  }
}

TEST(RangeSearchTest, test_hnsw_range_search_l2) {
  auto [p_base, p_query] = GetDataSet();
  auto& base = *p_base;
  auto& query = *p_query;

  std::cout << "======================= l2_distance <= 1 =======================\n";
  auto results = EvalHnsw(MetricType::kL2Distance, 1, -1, base, query);
  for (auto& [_, __, metrics] : results) {
    EXPECT_GE(metrics.recall, 0.5);
  }
}

TEST(RangeSearchTest, test_ivfpq_range_search_cos_with_limit) {
  auto [p_base, p_query] = GetDataSet();
  auto& base = *p_base;
  auto& query = *p_query;

  std::cout << "======================= CosineSimlarity >= 0.8 limit 10 =======================\n";
  auto results = EvalIvfPq(MetricType::kCosineSimilarity, 0.8, 10, base, query);
  for (auto& [_, __, metrics] : results) {
    EXPECT_GE(metrics.recall, 0.5);
  }
}

TEST(RangeSearchTest, test_ivfpq_range_search_cos) {
  auto [p_base, p_query] = GetDataSet();
  auto& base = *p_base;
  auto& query = *p_query;

  std::cout << "======================= CosineSimlarity >= 0.8 =======================\n";
  auto results = EvalIvfPq(MetricType::kCosineSimilarity, 0.8, -1, base, query);
  for (auto& [_, __, metrics] : results) {
    EXPECT_GE(metrics.recall, 0.5);
  }
}
TEST(RangeSearchTest, test_ivfpq_range_search_l2_with_limit) {
  auto [p_base, p_query] = GetDataSet();
  auto& base = *p_base;
  auto& query = *p_query;

  std::cout << "======================= l2_distance <= 1 limit 10 =======================\n";
  auto results = EvalIvfPq(MetricType::kL2Distance, 1, 10, base, query);
  for (auto& [_, __, metrics] : results) {
    EXPECT_GE(metrics.recall, 0.5);
  }
}

TEST(RangeSearchTest, test_ivfpq_range_search_l2) {
  auto [p_base, p_query] = GetDataSet();
  auto& base = *p_base;
  auto& query = *p_query;

  std::cout << "======================= l2_distance <= 1 =======================\n";
  auto results = EvalIvfPq(MetricType::kL2Distance, 1, -1, base, query);
  for (auto& [_, __, metrics] : results) {
    EXPECT_GE(metrics.recall, 0.5);
  }
}

namespace {

struct EvenIdFilter : IdFilter {
  bool IsMember(idx_t id) const override { return id % 2 == 0; }
};

}  // namespace

TEST(RangeSearchTest, ids_only_overload_applies_the_filter) {
  auto [p_base, p_query] = GetDataSet();
  ArraySeqView base{.data = reinterpret_cast<uint8_t*>(p_base->data()),
                    .dim = dim,
                    .size = nb,
                    .elem_type = PrimitiveType::kFloatType};
  PrimitiveSeqView query{.data = reinterpret_cast<uint8_t*>(p_query->data()),
                         .size = dim,
                         .elem_type = PrimitiveType::kFloatType};
  std::vector<int64_t> row_ids(nb);
  std::iota(row_ids.begin(), row_ids.end(), 0);

  for (auto type : {IndexType::kFaissHnsw, IndexType::kFaissIvfPq, IndexType::kFaissIvfSq,
                    IndexType::kFaissIvfRaBitQ}) {
    IndexMeta meta;
    meta.SetMetaVersion(0);
    meta.SetIndexFamily(IndexFamily::kVectorIndex);
    meta.SetIndexType(type);
    meta.common_params()["dim"] = dim;
    meta.common_params()["is_vector_normed"] = false;
    meta.common_params()["metric_type"] = MetricType::kL2Distance;
    if (type != IndexType::kFaissHnsw) {
      meta.index_params()["nlist"] = 4;
      meta.search_params()["nprobe"] = 4;
    }
    if (type == IndexType::kFaissIvfPq) meta.index_params()["M"] = 4;

    const std::string path = "/tmp/tenann_range_search_filter.index";
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->EnableCustomRowId().Open(path).Add({base}, row_ids.data()).Flush().Close();
    auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
    searcher->ReadIndex(path);
    std::remove(path.c_str());

    // Every row is within the range.
    const EvenIdFilter even;
    std::vector<int64_t> ids;
    std::vector<int64_t> ids_with_distances;
    std::vector<float> distances;
    searcher->RangeSearch(query, 1e6f, -1, AnnSearcher::kAscending, &ids, &even);
    searcher->RangeSearch(query, 1e6f, -1, AnnSearcher::kAscending, &ids_with_distances,
                          &distances, &even);
    EXPECT_FALSE(ids.empty()) << "index type " << type;
    EXPECT_EQ(ids, ids_with_distances) << "index type " << type;
    EXPECT_TRUE(std::all_of(ids.begin(), ids.end(), [](int64_t id) { return id % 2 == 0; }))
        << "index type " << type;
  }
}
