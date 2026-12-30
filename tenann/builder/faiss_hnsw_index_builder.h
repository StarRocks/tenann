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

#include <cstddef>
#include <memory>
#include <vector>

#include "tenann/builder/faiss_index_builder_with_buffer.h"
#include "tenann/index/parameters.h"

namespace faiss {
class IndexHNSW;
struct HNSW;
struct Index;
}  // namespace faiss

namespace tenann {

class HnswBuildStorage;

/// Index builder for the faiss HNSW family, including HNSWFlat (no
/// quantization) and quantized variants (HNSWSQ4/SQ8/PQ).
///
/// Rows reach faiss in batches, so faiss's hnsw_add_vertices can engage its
/// OpenMP parallel region (guarded by n > 100) instead of inserting per row.
///
/// Add() rows are staged straight into the index's own storage, with no
/// separate buffer or transform copy, and the graph is built for every
/// SetFlushThresholdRows() rows and at Flush(). Rows join the graph, and
/// ntotal, only then. Building the graph is part of FlushTotalTime.
///
/// The quantized variants stage their rows the same way, and at the first
/// Flush() train the quantizer on all of them, so the index is the faiss
/// HNSWSQ/HNSWPQ it always was:
/// - PQ builds its graph on the rows, as Flat does, then encodes them. faiss
///   would prune neighbors on PQ's code-to-code table, which is far coarser
///   than the distances a search uses.
/// - SQ encodes the rows, then builds its graph on the codes in one batch at
///   Flush(), as faiss does: those are the distances its search uses.
/// - RaBitQ builds its graph on the rows, as PQ does. At Flush() the rows are rotated (padded to
///   128 or a multiple of 256 dimensions) and encoded against the mean of the finite rows; the
///   RaBitQ storage takes the rows' place and the rotation joins the index's transform chain. A
///   rotation keeps every distance, so the graph holds in the rotated space.
/// Rows added after the first Flush() go through the parent
/// (FaissIndexBuilderWithBuffer), straight into the quantized storage. RaBitQ refuses them:
/// inserting a row compares stored vectors with each other, which RaBitQ codes can't do.
///
/// With the writer options pipnn_fanout and pipnn_candidates the first Flush() builds the whole
/// graph in one batch with PiPNN (tenann/index/internal/pipnn) instead of inserting row by row. The
/// index and its file are the same faiss HNSW either way. Rows then stay staged past the flush
/// threshold until that Flush(), which falls back to insertion, in the batches Add() would have
/// built, when PiPNN does not apply: fewer rows than pipnn_min_rows (4096 at least), inner
/// product rows of uneven lengths, a CPU without AVX2 and FMA (on arm64, without the byte dot
/// products of Armv8.2), rows that can't be encoded, or no memory for the batch build.
/// graph_build_info() tells which it was.
class FaissHnswIndexBuilder final : public FaissIndexBuilderWithBuffer {
 public:
  explicit FaissHnswIndexBuilder(const IndexMeta& meta);
  virtual ~FaissHnswIndexBuilder();

  T_FORBID_COPY_AND_ASSIGN(FaissHnswIndexBuilder);
  T_FORBID_MOVE(FaissHnswIndexBuilder);

  /// Minimum number of training rows required by the configured quantizer.
  ///   Flat:        0  (no training)
  ///   SQ4 / SQ8:   1  (per-dimension scalar quantizer; faiss accepts very
  ///                    small training sets but requires at least one row)
  ///   PQ:          (1 << nbits_pq) * 100  (faiss recommendation)
  ///   RaBitQ:      0  (encodes against the rows' mean; an empty index is
  ///                    written as one)
  ///
  /// Callers (e.g. async build in StarRocks) can use this to decide whether
  /// to skip building and fall back to brute-force when too few rows are
  /// available.
  size_t GetMinTrainRows() const;

  IndexBuilder& Flush() override;

  GraphBuildInfo graph_build_info() const override { return graph_build_info_; }

 protected:
  IndexRef InitIndex() override;

  void AddRaw(const TypedSliceIterator<float>& input_row_iterator) override;
  void AddWithRowIds(const TypedSliceIterator<float>& input_row_iterator,
                     const idx_t* row_ids) override;
  void AddWithRowIdsAndNullFlags(const TypedSliceIterator<float>& input_row_iterator,
                                 const idx_t* row_ids, const uint8_t* null_flags) override;

 private:
  // Rows are written straight into the build storage (normalized there for cosine), and the graph
  // is built for every flush_threshold_rows_ of them, so no row buffer or transform copy exists.
  void StageRow(const float* row, const idx_t* row_id);
  void BuildStaged(bool held_back = false);
  // What rules a requested PiPNN build out before any row is seen, or kNone.
  GraphBuildInfo::PipnnSkip PipnnSkipAtOpen() const;
  // Builds the graph of all staged rows into |graph| and leaves the index alone. Returns false,
  // with the reason in graph_build_info_, when the rows are left to insertion.
  bool BuildGraphWithPipnn(std::unique_ptr<faiss::HNSW>* graph);
  // Flat, PQ: puts a graph built over the staged rows in place; the rows join the storage.
  void AdoptGraph(faiss::HNSW* graph);
  // PQ: trains the quantizer on the rows the graph was built on, encodes them and puts the
  // quantized storage in place of the float rows.
  void EncodeIntoQuantizedStorage();
  // SQ: trains the quantizer on the staged rows, puts the quantized storage in place and builds the
  // graph on the codes, or takes |graph| when PiPNN built it already.
  void BuildOnQuantizedStorage(faiss::HNSW* graph);
  // Hands the quantized storage to the index, frees the float rows, and marks the index trained
  // when it holds rows (untrained otherwise, as the buffered path leaves it).
  void TakeQuantizedStorage(bool trained);
  // RaBitQ: rotates and encodes the rows the graph was built on, puts the RaBitQ storage in place
  // of the float rows and appends the rotation to the transform chain.
  void EncodeIntoRaBitQStorage();
  void CheckGraphIntact() const;
  // RaBitQ: rows can only be added before the first Flush().
  void CheckCanAddRows() const;

  FaissHnswIndexParams index_params_;
  FaissHnswSearchParams search_params_;

  // Owned by the index while rows are staged; null once a quantized index has been encoded, or for
  // a storage this builder can't stage into.
  HnswBuildStorage* build_storage_ = nullptr;
  // The SQ/PQ storage the factory made, set aside until the first Flush() encodes the rows into it.
  std::unique_ptr<faiss::Index> quantized_storage_;
  // SQ: the graph is built on the codes at Flush(); the build storage only holds the rows until
  // then.
  bool graph_on_codes_ = false;
  bool rabitq_ = false;
  bool normalize_rows_ = false;
  // Every row has unit length once it is in the storage: normalized here, or declared so.
  bool unit_rows_ = false;
  // PiPNN is requested and nothing known at Open() rules it out: rows stay staged until the first
  // Flush(), which builds the graph over all of them at once.
  bool pipnn_pending_ = false;
  GraphBuildInfo::PipnnSkip pipnn_skip_at_open_ = GraphBuildInfo::PipnnSkip::kNone;
  // A PiPNN build normalized the staged rows and then gave up: insertion must not do it again.
  bool staged_rows_normalized_ = false;
  GraphBuildInfo graph_build_info_;
  std::vector<idx_t> staged_ids_;
  // Set while a graph build mutates the index; still set afterwards only if that build threw,
  // leaving the graph, storage and IDMap out of step, so the index must not be added to or written.
  bool graph_broken_ = false;
};

}  // namespace tenann
