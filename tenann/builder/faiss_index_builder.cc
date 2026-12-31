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

#include "tenann/builder/faiss_index_builder.h"

#include "faiss/Index.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/metric_util.h"
#include "tenann/index/internal/sq8_fold.h"
#include "tenann/index/parameter_serde.h"
#include "tenann/util/runtime_profile_macros.h"

namespace tenann {

FaissIndexBuilder::FaissIndexBuilder(const IndexMeta& meta) : IndexBuilder(meta) {
  FetchParameters(meta, &common_params_);
  FetchParameters(meta, &extra_params_);
  FetchParameters(meta, &index_writer_options_);

  T_CHECK(common_params_.metric_type == MetricType::kL2Distance ||
          common_params_.metric_type == MetricType::kCosineSimilarity ||
          common_params_.metric_type == MetricType::kInnerProduct)
      << "only l2_distance, cosine_similarity and inner_product are supported";

  physical_metric_ = ResolveBuildMetric(static_cast<MetricType>(common_params_.metric_type),
                                        ParseCosineBackend(index_writer_options_.cosine_backend));
}

FaissIndexBuilder::~FaissIndexBuilder() = default;

IndexBuilder& FaissIndexBuilder::SetFlushThresholdRows(size_t rows) {
  flush_threshold_rows_ = rows;
  return *this;
}

IndexBuilder& FaissIndexBuilder::Open() {
  try {
    T_SCOPED_TIMER(open_total_timer_);
    T_LOG_IF(ERROR, is_opened_) << "index builder has already been opened";

    memory_only_ = true;
    index_save_path_ = "";
    index_ref_ = InitIndex();
    SetOpenState();
    return *this;
  }
  CATCH_FAISS_ERROR;
}

IndexBuilder& FaissIndexBuilder::Open(const std::string& path) {
  try {
    T_SCOPED_TIMER(open_total_timer_);
    T_LOG_IF(ERROR, is_opened_) << "index builder has already been opened";

    memory_only_ = false;
    index_save_path_ = path;
    index_ref_ = InitIndex();
    SetOpenState();
  }
  CATCH_FAISS_ERROR;

  return *this;
}

IndexBuilder& FaissIndexBuilder::Add(const std::vector<SeqView>& input_columns,
                                     const idx_t* row_ids, const uint8_t* null_flags,
                                     bool inputs_live_longer_than_this) {
  try {
    T_SCOPED_TIMER(add_total_timer_);

    // check builder states
    T_LOG_IF(ERROR, !is_opened_) << "index builder has not been opened";
    T_LOG_IF(ERROR, is_closed_) << "index builder has already been closed";
    T_LOG_IF(ERROR, this->use_custom_row_id_ && (row_ids == nullptr))
        << "custom rowid is enabled, please add data with rowids";
    T_LOG_IF(ERROR, !this->use_custom_row_id_ && (row_ids != nullptr))
        << "custom rowid is disabled, adding data with rowids is not supported";
    T_LOG_IF(ERROR, !this->use_custom_row_id_ && (null_flags != nullptr))
        << "custom rowid is disabled, adding data with null flags is not supported";

    // check input parameters
    T_CHECK(input_columns.size() == 1);
    auto input_seq_type = input_columns[0].seq_view_type;
    T_CHECK(input_seq_type == SeqViewType::kArraySeqView ||
            input_seq_type == SeqViewType::kVlArraySeqView);
    const PrimitiveType elem_type = (input_seq_type == SeqViewType::kArraySeqView)
                                        ? input_columns[0].seq_view.array_seq_view.elem_type
                                        : input_columns[0].seq_view.vl_array_seq_view.elem_type;
    T_CHECK(elem_type == PrimitiveType::kFloatType);

    inputs_live_longer_than_this_ = inputs_live_longer_than_this;

    // add data to index
    AddColumn(input_columns[0], row_ids, null_flags);
  }
  CATCH_FAISS_ERROR;

  return *this;
}

IndexBuilder& FaissIndexBuilder::Flush() {
  try {
    T_SCOPED_TIMER(flush_total_timer_);

    T_LOG_IF(ERROR, !is_opened_) << "index builder has not been opened";
    T_LOG_IF(ERROR, index_ref_ == nullptr) << "index has not been built";

    AddWaitingRows();
    data_buffer_.shrink_to_fit();
    id_buffer_.shrink_to_fit();
    // Before the write: the writer may publish the index to the cache, where it is searched.
    FoldSq8Storage(GetFaissIndex());
    index_writer_->WriteIndex(index_ref_, index_save_path_, memory_only_);
  }
  CATCH_FAISS_ERROR;

  return *this;
}

void FaissIndexBuilder::Close() {
  // @TODO(petri): clear buffer
  T_LOG_IF(ERROR, !is_opened_) << "index builder has not been opened";
  SetCloseState();
}

bool FaissIndexBuilder::is_opened() { return is_opened_; }

bool FaissIndexBuilder::is_closed() { return is_closed_; }

void FaissIndexBuilder::PrepareProfile() {
  open_total_timer_ = T_ADD_TIMER(profile_, "OpenTotalTime");
  add_total_timer_ = T_ADD_TIMER(profile_, "AddTotalTime");
  flush_total_timer_ = T_ADD_TIMER(profile_, "FlushTotalTime");
  close_total_timer_ = T_ADD_TIMER(profile_, "CloseTotalTime");
}

void FaissIndexBuilder::AddColumn(const SeqView& column, const idx_t* row_ids,
                                  const uint8_t* null_flags) {
  std::unique_ptr<TypedSliceIterator<float>> rows;
  if (column.seq_view_type == SeqViewType::kArraySeqView) {
    rows = std::make_unique<TypedSliceIterator<float>>(column.seq_view.array_seq_view);
  } else {
    rows = std::make_unique<TypedSliceIterator<float>>(column.seq_view.vl_array_seq_view);
    CheckDimension(*rows, common_params_.dim);
  }

  // Add() refused null flags without row ids.
  if (row_ids == nullptr) {
    AddRaw(*rows);
  } else if (null_flags == nullptr) {
    AddWithRowIds(*rows, row_ids);
  } else {
    AddWithRowIdsAndNullFlags(*rows, row_ids, null_flags);
  }
}

void FaissIndexBuilder::AddRaw(const TypedSliceIterator<float>& input_row_iterator) {
  if (GetFaissIndex()->is_trained) {
    AddToIndex(input_row_iterator.size(), input_row_iterator.data(), nullptr);
  } else {
    KeepForFlush(input_row_iterator, nullptr);
  }
}

void FaissIndexBuilder::AddWithRowIds(const TypedSliceIterator<float>& input_row_iterator,
                                      const idx_t* row_ids) {
  if (GetFaissIndex()->is_trained) {
    AddToIndex(input_row_iterator.size(), input_row_iterator.data(), row_ids);
  } else {
    KeepForFlush(input_row_iterator, row_ids);
  }
}

void FaissIndexBuilder::AddWithRowIdsAndNullFlags(
    const TypedSliceIterator<float>& input_row_iterator, const idx_t* row_ids,
    const uint8_t* null_flags) {
  CopyReferencedRows();
  input_row_iterator.ForEach([=](idx_t i, const float* slice_data, idx_t slice_length) {
    if (null_flags[i] == 0) {
      data_buffer_.insert(data_buffer_.end(), slice_data, slice_data + slice_length);
      id_buffer_.push_back(row_ids[i]);
    }
  });
  if (GetFaissIndex()->is_trained && flush_threshold_rows_ > 0 &&
      id_buffer_.size() >= flush_threshold_rows_) {
    AddWaitingRows();
  }
}

void FaissIndexBuilder::TrainIndex(idx_t n, const float* x) { GetFaissIndex()->train(n, x); }

void FaissIndexBuilder::AddToIndex(idx_t n, const float* x, const idx_t* ids) {
  if (ids != nullptr) {
    GetFaissIndex()->add_with_ids(n, x, ids);
  } else {
    GetFaissIndex()->add(n, x);
  }
}

void FaissIndexBuilder::KeepForFlush(const TypedSliceIterator<float>& rows, const idx_t* row_ids) {
  const bool is_only_batch = referenced_rows_ == nullptr && data_buffer_.empty();
  if (inputs_live_longer_than_this_ && is_only_batch) {
    referenced_rows_ = std::make_unique<TypedSliceIterator<float>>(rows);
    referenced_ids_ = row_ids;
  } else {
    CopyReferencedRows();
    CopyToBuffer(rows, row_ids);
  }
}

void FaissIndexBuilder::CopyToBuffer(const TypedSliceIterator<float>& rows, const idx_t* row_ids) {
  data_buffer_.insert(data_buffer_.end(), rows.data(),
                      rows.data() + rows.size() * common_params_.dim);
  if (row_ids != nullptr) {
    id_buffer_.insert(id_buffer_.end(), row_ids, row_ids + rows.size());
  }
}

void FaissIndexBuilder::CopyReferencedRows() {
  if (referenced_rows_ == nullptr) return;
  CopyToBuffer(*referenced_rows_, referenced_ids_);
  referenced_rows_.reset();
  referenced_ids_ = nullptr;
}

void FaissIndexBuilder::AddWaitingRows() {
  if (referenced_rows_ == nullptr && data_buffer_.empty()) return;

  idx_t n = data_buffer_.size() / common_params_.dim;
  const float* x = data_buffer_.data();
  const idx_t* ids = id_buffer_.empty() ? nullptr : id_buffer_.data();
  if (referenced_rows_ != nullptr) {
    n = referenced_rows_->size();
    x = referenced_rows_->data();
    ids = referenced_ids_;
  }
  if (!GetFaissIndex()->is_trained) TrainIndex(n, x);
  // All at once: faiss only builds an HNSW graph with several threads for large batches.
  AddToIndex(n, x, ids);

  // Forgotten, so another Flush() does not add them again.
  data_buffer_.clear();
  id_buffer_.clear();
  referenced_rows_.reset();
  referenced_ids_ = nullptr;
}

void FaissIndexBuilder::CheckDimension(const TypedSliceIterator<float>& input_column, idx_t dim) {
  // check vector sizes
  input_column.ForEach([=](idx_t i, const float* slice_data, idx_t slice_lengh) {
    T_LOG_IF(ERROR, slice_lengh != dim)
        << "invalid size for vector " << i << " : expected " << dim << " but got " << slice_lengh;
  });
}

faiss::Index* FaissIndexBuilder::GetFaissIndex() {
  return static_cast<faiss::Index*>(index_ref_->index_raw());
}

void FaissIndexBuilder::SetOpenState() {
  is_opened_ = true;
  is_closed_ = false;
}

void FaissIndexBuilder::SetCloseState() {
  is_opened_ = false;
  is_closed_ = true;
}

}  // namespace tenann
