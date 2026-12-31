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

#include "test/faiss_test_base.h"

#include "tenann/index/default_index_cache.h"

#include "faiss_test_base.h"

namespace tenann {

void FaissTestBase::TearDown() {
  DefaultIndexCache::GetGlobalInstance()->SetCapacity(cache_capacity_);
}

void FaissTestBase::SetUp() {
  cache_capacity_ = DefaultIndexCache::GetGlobalInstance()->capacity();
  SetVLogLevel(VERBOSE_DEBUG);

  meta_.common_params()["dim"] = 128;
  meta_.common_params()["metric_type"] = MetricType::kL2Distance;

  ids_.resize(nb_);
  for (int i = 0; i < nb_; i++) {
    ids_[i] = i;
  }
  id_view_ = PrimitiveSeqView{.data = reinterpret_cast<uint8_t*>(ids_.data()),
                              .size = static_cast<uint32_t>(nb_),
                              .elem_type = PrimitiveType::kInt64Type};

  null_flags_ = RandomBoolVectors(nb_, /*seed=*/1);

  // generate data and query
  base_ = RandomVectors(nb_, d_);
  base1_ = base_.data();
  base2_ = base_.data() + nb_ / 2;
  base_view_ = ArraySeqView{.data = reinterpret_cast<uint8_t*>(base_.data()),
                            .dim = d_,
                            .size = static_cast<uint32_t>(nb_),
                            .elem_type = PrimitiveType::kFloatType};
  base_view1_ = ArraySeqView{.data = reinterpret_cast<uint8_t*>(base_.data()),
                             .dim = d_,
                             .size = static_cast<uint32_t>(nb_ / 2),
                             .elem_type = PrimitiveType::kFloatType};
  base_view2_ = ArraySeqView{.data = reinterpret_cast<uint8_t*>(base_.data() + nb_ / 2 * d_),
                             .dim = d_,
                             .size = static_cast<uint32_t>(nb_ - nb_ / 2),
                             .elem_type = PrimitiveType::kFloatType};

  int offset_num = nb_ + 1;
  offsets_.resize(offset_num);
  offsets_[0] = 0;
  for (int i = 1; i < offset_num; i++) {
    offsets_[i] = offsets_[i - 1] + d_;
  }
  base_vl_view_ = VlArraySeqView{.data = reinterpret_cast<uint8_t*>(base_.data()),
                                 .offsets = offsets_.data(),
                                 .size = static_cast<uint32_t>(nb_),
                                 .elem_type = PrimitiveType::kFloatType};

  query_ = RandomVectors(nq_, d_, /*seed=*/1);
  for (int i = 0; i < nq_; i++) {
    auto query_view = PrimitiveSeqView{.data = reinterpret_cast<uint8_t*>(query_.data() + i * d_),
                                       .size = d_,
                                       .elem_type = PrimitiveType::kFloatType};
    query_view_.push_back(query_view);
  }

  result_ids_.resize(nq_ * k_);
  accurate_query_result_ids_.resize(nq_ * k_);
  id_filter_count_ = int(4 * sqrt(nb_));
}

void FaissTestBase::InitFaissHnswMeta() {
  faiss_hnsw_meta_.SetMetaVersion(0);
  faiss_hnsw_meta_.SetIndexFamily(IndexFamily::kVectorIndex);
  faiss_hnsw_meta_.SetIndexType(IndexType::kFaissHnsw);
  faiss_hnsw_meta_.common_params()["dim"] = 128;
  faiss_hnsw_meta_.common_params()["is_vector_normed"] = false;
  faiss_hnsw_meta_.common_params()["metric_type"] = MetricType::kL2Distance;
  faiss_hnsw_meta_.index_params()["efConstruction"] = 40;
  faiss_hnsw_meta_.index_params()["M"] = 16;
  faiss_hnsw_meta_.search_params()["efSearch"] = 40;
  faiss_hnsw_meta_.search_params()["check_relative_distance"] = true;
  faiss_hnsw_meta_.extra_params()["comments"] = "my comments";
  faiss_hnsw_meta_.index_writer_options()["write_index_cache"] = true;
  faiss_hnsw_meta_.index_writer_options()["custom_cache_key"] = "test";
  faiss_hnsw_meta_.index_reader_options()["cache_index_file"] = false;
}

void FaissTestBase::InitFaissIvfPqMeta() {
  int dim = 8;
  nb() = 1000;
  d() = dim;
  faiss_ivf_pq_meta_.SetMetaVersion(0);
  faiss_ivf_pq_meta_.SetIndexFamily(IndexFamily::kVectorIndex);
  faiss_ivf_pq_meta_.SetIndexType(IndexType::kFaissIvfPq);
  faiss_ivf_pq_meta_.common_params()["dim"] = dim;
  faiss_ivf_pq_meta_.common_params()["is_vector_normed"] = false;
  faiss_ivf_pq_meta_.common_params()["metric_type"] = MetricType::kL2Distance;
  faiss_ivf_pq_meta_.index_params()["nlist"] = int(4 * sqrt(nb_));
  faiss_ivf_pq_meta_.index_params()["M"] = 4;
  faiss_ivf_pq_meta_.index_params()["nbits"] = 8;
  faiss_ivf_pq_meta_.search_params()["nprobe"] = int(4 * sqrt(nb_));
  faiss_ivf_pq_meta_.search_params()["max_codes"] = size_t(0);
  faiss_ivf_pq_meta_.search_params()["scan_table_threshold"] = size_t(0);
  faiss_ivf_pq_meta_.search_params()["polysemous_ht"] = int(0);
  faiss_ivf_pq_meta_.extra_params()["comments"] = "my comments";
  faiss_ivf_pq_meta_.index_writer_options()["write_index_cache"] = false;
  faiss_ivf_pq_meta_.index_reader_options()[tenann::IndexReaderOptions::cache_index_file_key] = false;
}

std::vector<uint8_t> FaissTestBase::RandomBoolVectors(uint32_t n, int seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> data(n);
  std::uniform_int_distribution<int> dis(0, 1);

  for (size_t i = 0; i < n; i++) {
    data[i] = dis(rng);
  }
  return data;
}

std::vector<float> FaissTestBase::RandomVectors(uint32_t n, uint32_t dim, int seed) {
  std::mt19937 rng(seed);
  std::vector<float> data(n * dim);
  std::uniform_real_distribution<> distrib;
  for (size_t i = 0; i < n * dim; i++) {
    data[i] = distrib(rng);
  }
  return data;
}

float FaissTestBase::EuclideanDistance(const float* v1, const float* v2) {
  float sum = 0.0;
  for (size_t i = 0; i < d_; i++) {
    float diff = *(v2 + i) - *(v1 + i);
    sum += diff * diff;
  }

  // return std::sqrt(sum); faiss not sqrt
  return sum;
}

// Initialize different accurate_query_result_ids_ for different test cases.
// When use_custom_row_id is true, null_flags_ will take effect.
// id_filter_count limits which IDs are considered valid: [0, id_filter_count)
void FaissTestBase::InitAccurateQueryResult(bool use_custom_row_id, int id_filter_count) {
  accurate_query_result_ids_.clear();
  // search index
  for (int i = 0; i < nq_; i++) {
    std::vector<std::pair<int, double>> distances;
    for (int j = 0; j < nb_ && j < id_filter_count; j++) {
      // null_flags_ is invalid if we do not use custom rowid
      // thus we shouldn't share the same groud-truth set for all tests.
      if (!use_custom_row_id || null_flags_[j] == 0) {
        float distance = EuclideanDistance(query_.data() + i * d_, base_.data() + j * d_);
        distances.push_back(std::make_pair(j, distance));
      }
    }

    std::sort(distances.begin(), distances.end(),
              [](const auto& a, const auto& b) { return a.second < b.second; });

    // If distances has fewer than k_ elements, pad with <-1, 0>
    int original_size = distances.size();
    distances.resize(k_);
    for (int i = original_size; i < distances.size(); i++) {
      distances[i] = std::make_pair(-1, 0);
    }

    for (int j = 0; j < k_; j++) {
      accurate_query_result_ids_[i * k_ + j] = distances[j].first;
    }
  }
}

// Different index creation methods produce different expected query results
void FaissTestBase::CreateAndWriteFaissHnswIndex(bool use_custom_row_id, int id_filter_count) {
  InitAccurateQueryResult(use_custom_row_id, id_filter_count);

  if (use_custom_row_id) {
    faiss_hnsw_index_builder_->EnableCustomRowId()
        .Open(index_with_primary_key_path_)
        .Add({base_view_}, ids_.data(), null_flags_.data())
        .Flush()
        .Close();
  } else {
    faiss_hnsw_index_builder_->Open(index_with_primary_key_path_)
        .Add({base_view_}, nullptr, nullptr)
        .Flush()
        .Close();
  }
  meta_ = faiss_hnsw_meta_;
}

// Different index creation methods produce different expected query results
void FaissTestBase::CreateAndWriteFaissIvfPqIndex(bool use_custom_row_id, int id_filter_count) {
  InitAccurateQueryResult(use_custom_row_id, id_filter_count);

  // use_custom_row_id also determines whether to use null_flags
  if (use_custom_row_id) {
    faiss_ivf_pq_index_builder_->EnableCustomRowId()
        .Open(index_with_primary_key_path_)
        .Add({base_view_}, ids_.data(), null_flags_.data())
        .Flush()
        .Close();
  } else {
    faiss_ivf_pq_index_builder_->Open(index_with_primary_key_path_)
        .Add({base_view_}, nullptr, nullptr)
        .Flush()
        .Close();
  }

  meta_ = faiss_ivf_pq_meta_;
}

void FaissTestBase::MultiAddCreateAndWriteFaissIvfPqIndex() {
  InitAccurateQueryResult(false, INT_MAX);

  faiss_ivf_pq_index_builder_->Open(index_with_primary_key_path_)
      .Add({base_view1_}, nullptr, nullptr)
      .Add({base_view2_}, nullptr, nullptr)
      .Flush()
      .Close();

  meta_ = faiss_ivf_pq_meta_;
}

void FaissTestBase::ReadIndexAndDefaultSearch(size_t limit_cache_capacity) {
  ann_searcher_ = AnnSearcherFactory::CreateSearcherFromMeta(meta_);
  if (limit_cache_capacity) {
    // SetCapacity lives on DefaultIndexCache, not the IndexCache interface.
    DefaultIndexCache::GetGlobalInstance()->SetCapacity(limit_cache_capacity);
  }

  // load index from disk file
  ann_searcher_->ReadIndex(index_with_primary_key_path_);

  result_ids_.resize(nq_ * k_);

  // search index
  for (int i = 0; i < nq_; i++) {
    ann_searcher_->AnnSearch(query_view_[i], k_, result_ids_.data() + i * k_);
  }
}

bool FaissTestBase::RecallCheckResult_80Percent() { return ComputeRecall() > 0.8; }

float FaissTestBase::ComputeRecall() {
  printf("ComputeRecall >>>>>>>>>>>>> nq %d nb %d\n", nq_, nb_);
  float recall_sum = 0;
  for (int i = 0; i < nq_; i++) {
    printf("accurate_id(%d): \n", i);
    std::set<int> accurate_set;
    for (int j = 0; j < k_; j++) {
      auto accurate_id = accurate_query_result_ids_[i * k_ + j];
      accurate_set.insert(accurate_id);
      printf("%d ", accurate_id);
    }
    int hit = 0;

    printf("\nresult_ids(%d): \n", i);
    for (int j = 0; j < k_; j++) {
      auto result_id = result_ids_[i * k_ + j];
      printf("%d ", result_id);
      if (accurate_set.find(result_id) != accurate_set.end()) {
        hit++;
      }
    }
    float recall_i = hit * 1.0 / k_;
    printf("query %d: recall rate:%f\n", i, recall_i);
    recall_sum += recall_i;
  }
  float result = recall_sum / nq_;
  printf("Aggregate Recall:%f\n", result);
  return result;
}

}  // namespace tenann