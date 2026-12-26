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
#include <cstdint>

#include "faiss/IndexFlat.h"
#include "tenann/builder/memory_accountant.h"
#include "tenann/common/macros.h"

namespace tenann {

/// Float storage of an HNSW Flat index under construction.
///
/// Rows are staged straight into the storage, so faiss's add() does not copy them: it only extends
/// the view over rows that are already in place. With an accountant the rows live in an anonymous
/// mapping charged to it, which grows with mremap instead of copying; without one they are on the
/// heap. While the graph is built it can serve distances from an 8-bit copy of the rows. Graph
/// construction is bound by the latency of reading candidate vectors, and a quarter of the bytes
/// roughly halves it; the stored vectors, the written index and search stay float. It serializes
/// as a plain IndexFlat.
///
/// The codes are a view over that block, so the faiss calls that resize codes in place
/// (remove_ids, merge_from, add_sa_codes) throw instead of asserting, and a copy of the index
/// (faiss::clone_index) must not outlive it. Read it back from its serialized form instead.
class HnswBuildStorage : public faiss::IndexFlat {
 public:
  /// |normalized|: every value lies in [-1, 1], so the 8-bit range spans the rows' exact extremes;
  /// other rows take it from quantiles, ignoring an outlier tail.
  HnswBuildStorage(faiss::idx_t d, faiss::MetricType metric, MemoryAccountantPtr accountant,
                   bool int8_build, bool normalized);
  ~HnswBuildStorage() override;

  T_FORBID_COPY_AND_ASSIGN(HnswBuildStorage);

  /// Space for the next staged row; valid until the next call. Staged rows join ntotal on add().
  float* StageRow();
  faiss::idx_t num_staged() const { return num_staged_; }
  float* staged_data() const { return xb() + ntotal * d; }

  /// Drops the 8-bit copy, so distances are float from then on, and returns the block's spare
  /// capacity, so a finished index holds only its rows. Later rows grow it again.
  void FinishBuild();
  /// Frees the 8-bit copy alone; distances are float from then on. For a graph that is built
  /// without the storage's distances.
  void DropInt8() noexcept;
  size_t capacity() const { return capacity_; }

  /// Rows already staged are taken in place; any other input is copied in first.
  void add(faiss::idx_t n, const float* x) override;
  void reset() override;
  faiss::DistanceComputer* get_distance_computer() const override;

  /// Whether 8-bit distances served any part of the build so far. Stays set after FinishBuild().
  bool int8_used() const { return int8_used_; }

  /// Whether this CPU has an 8-bit distance kernel; without one the build stays float.
  static bool Int8BuildSupported();

  size_t remove_ids(const faiss::IDSelector& sel) override;
  void merge_from(faiss::Index& otherIndex, faiss::idx_t add_id = 0) override;
  void add_sa_codes(faiss::idx_t n, const uint8_t* x, const faiss::idx_t* xids) override;

 private:
  float* xb() const { return reinterpret_cast<float*>(rows_); }
  void Reserve(size_t rows);
  void SyncView();
  // 8-bit codes for rows [from, to); widens the range (re-encoding earlier rows) when the rows'
  // bulk falls outside it. A non-finite value turns the 8-bit build off.
  void Encode(size_t from, size_t to);
  // Returns false if a value in the rows is not finite.
  bool EncodeRows(size_t from, size_t to);
  void FreeRows() noexcept;

  MemoryAccountantPtr accountant_;
  uint8_t* rows_ = nullptr;  // float rows, capacity_ of them
  uint8_t* int8_ = nullptr;  // 8-bit codes, int8_capacity_ of them while int8_on_
  bool int8_on_ = false;
  mutable bool int8_used_ = false;
  size_t capacity_ = 0;
  size_t int8_capacity_ = 0;  // tracked apart from capacity_: the blocks grow one after the other
  faiss::idx_t num_staged_ = 0;
  bool normalized_ = false;
  bool has_range_ = false;
  float lo_ = 0;
  float scale_ = 1;  // code = round((x - lo_) * scale_)
};

namespace hnsw_build_internal {
/// Squared L2 over 8-bit codes with the kernel of |level| ("scalar", "avx2", "avx512"), one
/// candidate and four at once. Returns false when this CPU lacks the level. For tests.
bool L2U8WithLevel(const char* level, const uint8_t* q, const uint8_t* const* y, size_t d,
                   int64_t* one, int64_t* four);

/// The range an 8-bit copy spans for one batch of |count| values, before its margin: the exact
/// extremes of normalized rows, else the 0.1% and 99.9% quantiles of a sample. Returns false if no
/// value is finite. The PiPNN build encodes its rows by the same rule.
bool Int8Range(const float* x, size_t count, bool normalized, float* lo, float* hi);
/// The quantile range of n rows of d values with the d values of |center| subtracted from every
/// row: what Int8Range gives a copy of the rows less |center| that is not normalized. The PiPNN
/// build codes its rows around a row in their middle, where normalized rows have tails as any
/// others do: the exact extremes are those of the few rows farthest from it.
bool Int8RangeCentered(const float* x, size_t n, size_t d, const float* center, float* lo,
                       float* hi);
}  // namespace hnsw_build_internal

}  // namespace tenann
