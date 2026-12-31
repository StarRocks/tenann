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

#pragma once

#include <memory>
#include <vector>

#include "tenann/builder/index_builder.h"
#include "tenann/common/typed_seq_view.h"
#include "tenann/index/parameters.h"

namespace faiss {
class Index;
}  // namespace faiss

namespace tenann {

/// What the builders of all faiss indexes share: the checks of state and arguments, the rows that
/// wait for Flush(), and writing the index.
///
/// Rows wait while the index is untrained: Flush() trains it on all of them, then adds them in one
/// batch. A trained index gets its rows at once, but for those that come with null flags, which are
/// gathered until there are enough for a batch.
class FaissIndexBuilder : public IndexBuilder {
 public:
  explicit FaissIndexBuilder(const IndexMeta& meta);
  virtual ~FaissIndexBuilder();

  T_FORBID_COPY_AND_ASSIGN(FaissIndexBuilder);
  T_FORBID_MOVE(FaissIndexBuilder);

  IndexBuilder& Open() override;

  IndexBuilder& Open(const std::string& index_save_path) override;

  IndexBuilder& Add(const std::vector<SeqView>& input_columns, const idx_t* row_ids = nullptr,
                    const uint8_t* null_flags = nullptr,
                    bool inputs_live_longer_than_this = false) override;

  IndexBuilder& Flush() override;

  void Close() override;

  bool is_opened() override;
  bool is_closed() override;

  /// Once this many rows with null flags have been gathered for a trained index, they are added to
  /// it after that Add(), without waiting for Flush(). 0 leaves them all to Flush(). Rows of an
  /// untrained index always wait, as it is trained on all of them.
  IndexBuilder& SetFlushThresholdRows(size_t rows) override;

 protected:
  virtual IndexRef InitIndex() = 0;

  void PrepareProfile() override;

  // The rows of one Add(), by what comes with them.
  virtual void AddRaw(const TypedSliceIterator<float>& input_row_iterator);
  virtual void AddWithRowIds(const TypedSliceIterator<float>& input_row_iterator,
                             const idx_t* row_ids);
  virtual void AddWithRowIdsAndNullFlags(const TypedSliceIterator<float>& input_row_iterator,
                                         const idx_t* row_ids, const uint8_t* null_flags);

  // Trains the index on the rows that wait for the first Flush().
  virtual void TrainIndex(idx_t n, const float* x);

  // Adds rows to the index, which is trained; |ids| is null without custom row ids.
  virtual void AddToIndex(idx_t n, const float* x, const idx_t* ids);

  faiss::Index* GetFaissIndex();

  VectorIndexCommonParams common_params_;
  VectorIndexExtraParams extra_params_;
  IndexWriterOptions index_writer_options_;
  MetricType physical_metric_ = MetricType::kL2Distance;

  bool memory_only_ = false;
  bool is_opened_ = false;
  bool is_closed_ = false;

  // 256K rows by default, about 128 MiB with 128 dimensions.
  size_t flush_threshold_rows_ = 256ULL * 1024;

  RuntimeProfile::Counter* open_total_timer_ = nullptr;
  RuntimeProfile::Counter* add_total_timer_ = nullptr;
  RuntimeProfile::Counter* flush_total_timer_ = nullptr;
  RuntimeProfile::Counter* close_total_timer_ = nullptr;

 private:
  void AddColumn(const SeqView& column, const idx_t* row_ids, const uint8_t* null_flags);
  static void CheckDimension(const TypedSliceIterator<float>& input_column, idx_t dim);
  void SetOpenState();
  void SetCloseState();

  // Keeps rows for Flush(): the first batch by reference if it outlives the builder, any other as a
  // copy.
  void KeepForFlush(const TypedSliceIterator<float>& rows, const idx_t* row_ids);
  void CopyToBuffer(const TypedSliceIterator<float>& rows, const idx_t* row_ids);
  void CopyReferencedRows();
  // Trains the index on the rows that wait if it needs that, adds them, and forgets them.
  void AddWaitingRows();

  // Whether the rows of the current Add() outlive the builder.
  bool inputs_live_longer_than_this_ = false;
  // The rows that wait are either one referenced batch or in the buffer, never both.
  std::unique_ptr<TypedSliceIterator<float>> referenced_rows_;
  const idx_t* referenced_ids_ = nullptr;
  std::vector<float> data_buffer_;
  std::vector<idx_t> id_buffer_;
};

}  // namespace tenann
