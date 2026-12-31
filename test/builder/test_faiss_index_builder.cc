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

#include <sys/time.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>

#include "faiss/Index.h"
#include "test/faiss_test_base.h"

namespace tenann {

class FaissIndexBuilderTest : public FaissTestBase {};

// for FaissIndexBuilder common test
class TmpFassIndexBuilder : public FaissIndexBuilder {
 public:
  using FaissIndexBuilder::FaissIndexBuilder;
  virtual ~TmpFassIndexBuilder() = default;

  T_FORBID_COPY_AND_ASSIGN(TmpFassIndexBuilder);
  T_FORBID_MOVE(TmpFassIndexBuilder);

 protected:
  IndexRef InitIndex() override { return nullptr; }
};

TEST_F(FaissIndexBuilderTest, ConstructorArgsError) {
  // missing dim
  EXPECT_THROW(auto new_meta = meta(); new_meta.common_params().erase("dim");
               auto faiss_index_builder = std::make_unique<TmpFassIndexBuilder>(new_meta), Error);

  // missing metric_type
  EXPECT_THROW(auto new_meta = meta(); new_meta.common_params().erase("metric_type");
               auto faiss_index_builder = std::make_unique<TmpFassIndexBuilder>(new_meta), Error);

  // metric_type is invalid
  EXPECT_THROW(auto new_meta = meta(); new_meta.common_params()["metric_type"] = MetricType::kCosineDistance;
               auto faiss_index_builder = std::make_unique<TmpFassIndexBuilder>(new_meta), Error);
}

TEST_F(FaissIndexBuilderTest, Add) {
  // not open
  EXPECT_THROW(std::make_unique<TmpFassIndexBuilder>(meta())->Add({base_view()}), Error);

  // add after close
  EXPECT_THROW(auto hnsw_index_builder = std::make_unique<TmpFassIndexBuilder>(meta());
               hnsw_index_builder->Open(); hnsw_index_builder->Close();
               hnsw_index_builder->Add({base_view()}), Error);

  // use_custom_row_id_(true), row_ids(nullptr)
  EXPECT_THROW(std::make_unique<TmpFassIndexBuilder>(meta())->EnableCustomRowId().Open().Add({base_view()}), Error);

  // use_custom_row_id_(false), row_ids(not null)
  EXPECT_THROW(std::make_unique<TmpFassIndexBuilder>(meta())->Open().Add({base_view()}, ids().data()), Error);

  // input_columns.size() != 1
  EXPECT_THROW(std::make_unique<TmpFassIndexBuilder>(meta())->Open().Add({}), Error);
  EXPECT_THROW(std::make_unique<TmpFassIndexBuilder>(meta())->Open().Add({base_view(), base_view()}), Error);

  // (input_seq_type == SeqViewType::kArraySeqView || input_seq_type == SeqViewType::kVlArraySeqView) == false
  EXPECT_THROW(std::make_unique<TmpFassIndexBuilder>(meta())->Open().Add({id_view()}), Error);

  // elem_type != PrimitiveType::kFloatType
  // ArraySeqView
  EXPECT_THROW(auto new_base_view = base_view(); new_base_view.elem_type = PrimitiveType::kDoubleType;
               std::make_unique<TmpFassIndexBuilder>(meta())->Open().Add({new_base_view}), Error);
  // VlArraySeqView
  EXPECT_THROW(auto new_base_vl_view = base_vl_view(); new_base_vl_view.elem_type = PrimitiveType::kDoubleType;
               std::make_unique<TmpFassIndexBuilder>(meta())->Open().Add({new_base_vl_view}), Error);
}

namespace {

constexpr uint32_t kBatchDim = 16;
constexpr uint32_t kBatchRows = 600;

enum class Batch { kCopied, kReferenced, kWithNullFlags };

// The file of an index built from two batches of rows.
std::string BuildFromTwoBatches(IndexType type, Batch first, Batch second) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.SetIndexType(type);
  meta.common_params()["dim"] = kBatchDim;
  meta.common_params()["is_vector_normed"] = false;
  meta.common_params()["metric_type"] = MetricType::kL2Distance;
  meta.index_params()["nlist"] = 4;
  if (type == IndexType::kFaissIvfPq) meta.index_params()["M"] = 4;

  std::mt19937 rng(3);
  std::normal_distribution<float> normal;
  std::vector<float> rows(2 * kBatchRows * kBatchDim);
  for (auto& value : rows) value = normal(rng);
  std::vector<int64_t> ids(2 * kBatchRows);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = 10000 + i;
  const std::vector<uint8_t> no_nulls(kBatchRows, 0);

  const std::string path = "/tmp/tenann_two_batches.index";
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->EnableCustomRowId().Open(path);
  const Batch batches[] = {first, second};
  for (size_t i = 0; i < 2; ++i) {
    ArraySeqView view{
        .data = reinterpret_cast<uint8_t*>(rows.data() + i * kBatchRows * kBatchDim),
        .dim = kBatchDim,
        .size = kBatchRows,
        .elem_type = PrimitiveType::kFloatType};
    builder->Add({view}, ids.data() + i * kBatchRows,
                 batches[i] == Batch::kWithNullFlags ? no_nulls.data() : nullptr,
                 /*inputs_live_longer_than_this=*/batches[i] == Batch::kReferenced);
  }
  builder->Flush();
  EXPECT_EQ(static_cast<faiss::Index*>(builder->index_ref()->index_raw())->ntotal, 2 * kBatchRows);
  builder->Close();

  std::ifstream file(path, std::ios::binary);
  std::string content{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  std::remove(path.c_str());
  return content;
}

}  // namespace

// How a batch is handed over must not change the index, nor lose the batch before it.
TEST(FaissIndexBuilderBatchesTest, KeepsTheRowsOfEveryBatch) {
  for (auto type :
       {IndexType::kFaissIvfPq, IndexType::kFaissIvfSq, IndexType::kFaissIvfRaBitQ}) {
    const std::string copied = BuildFromTwoBatches(type, Batch::kCopied, Batch::kCopied);
    ASSERT_FALSE(copied.empty());
    for (auto first : {Batch::kCopied, Batch::kReferenced, Batch::kWithNullFlags}) {
      for (auto second : {Batch::kCopied, Batch::kReferenced, Batch::kWithNullFlags}) {
        EXPECT_TRUE(BuildFromTwoBatches(type, first, second) == copied)
            << "index type " << type << ", batches " << static_cast<int>(first) << " and "
            << static_cast<int>(second);
      }
    }
  }
}

}  // namespace tenann