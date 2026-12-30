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
struct HNSW;
struct Index;
}  // namespace faiss

namespace tenann {

class HnswBuildStorage;
class HnswQuantizer;
class MutableHnswIndex;
struct HnswCodes;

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
/// - RaBitQ builds its graph on the rows too, as its codes can't be compared with each other. At
///   Flush() the rows are rotated (padded to 128 or a multiple of 256 dimensions) and encoded
///   against the mean of the finite rows; the RaBitQ storage takes the rows' place and the rotation
///   joins the index's transform chain. A rotation keeps every distance, so the graph holds in the
///   rotated space.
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
  // Normalizes the next |n| staged rows if the index does that and it is not done yet.
  void NormalizeStaged(idx_t n);
  void BuildStaged(bool held_back = false);
  // What rules a requested PiPNN build out before any row is seen, or kNone.
  GraphBuildInfo::PipnnSkip PipnnSkipAtOpen() const;
  // Builds the graph of all staged rows into |graph| and leaves the index alone. Returns false,
  // with the reason in graph_build_info_, when the rows are left to insertion.
  bool BuildGraphWithPipnn(std::unique_ptr<faiss::HNSW>* graph);
  // Puts a graph built over the staged rows in place; the rows join the storage.
  void AdoptGraph(faiss::HNSW* graph);
  // After a graph build on the float rows: has the quantizer encode them and puts the codes in
  // their place. The graph stays. Nothing to do for Flat.
  void ReplaceRowsWithCodes();
  // For a quantizer whose graph is built on the codes: trains it on the staged rows and builds the
  // graph while the rows are encoded, or takes |graph| when PiPNN built it already.
  void BuildOnCodes(faiss::HNSW* graph);
  // Hands the codes to the index and frees the float rows. The index counts as trained when it
  // holds rows (untrained otherwise, as the buffered path leaves it).
  void InstallCodes(MutableHnswIndex* index, HnswCodes codes, bool trained);
  void CheckRowIds(const MutableHnswIndex& index, idx_t num_rows) const;
  void CheckGraphIntact() const;
  // An index of codes that rows can't be inserted into takes rows only before the first Flush().
  void CheckCanAddRows() const;

  FaissHnswIndexParams index_params_;
  FaissHnswSearchParams search_params_;
  const std::unique_ptr<HnswQuantizer> quantizer_;

  // Owned by the index while rows are staged; null once their codes have taken its place, or for
  // an index this builder can't stage into.
  HnswBuildStorage* build_storage_ = nullptr;
  // The storage the index was created with, set aside until the first Flush() trains it.
  std::unique_ptr<faiss::Index> untrained_storage_;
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
  // Set while a step runs that can't be done again; still set afterwards only if it threw. The
  // graph, storage and IDMap may be out of step then, or the storage for the codes is gone, so the
  // index must not be added to or written.
  bool graph_broken_ = false;
};

}  // namespace tenann
