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

#include <atomic>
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
/// as a plain IndexFlat. For inner product the 8-bit copy holds each row's direction, and its
/// length as a float behind it: the distances are the products of the rows, lengths included.
///
/// The codes are a view over that block, so the faiss calls that resize codes in place
/// (remove_ids, merge_from, add_sa_codes) throw instead of asserting, and a copy of the index
/// (faiss::clone_index) must not outlive it. Read it back from its serialized form instead.
class HnswBuildStorage : public faiss::IndexFlat {
 public:
  /// |normalized|: the rows have length 1, so under L2 no few of them can stretch the 8-bit range
  /// until its codes are too coarse for the others, and the build does not check for it.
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
  bool int8_used() const { return int8_used_.load(std::memory_order_relaxed); }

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
  // bulk falls outside it. A non-finite value, or codes too coarse to tell the rows apart, turn the
  // 8-bit build off.
  void Encode(size_t from, size_t to);
  // What a row is multiplied by before it is encoded: the inverse of its length for inner product,
  // whose codes are of directions, and 1 for L2.
  float EncodeFactor(size_t row) const;
  // Whether the codes of the first |rows| rows leave most pairs of them only a few steps apart.
  bool CodesTooCoarse(size_t rows) const;
  // Returns false if a value in the rows is not finite.
  bool EncodeRows(size_t from, size_t to);
  void FreeRows() noexcept;

  MemoryAccountantPtr accountant_;
  uint8_t* rows_ = nullptr;  // float rows, capacity_ of them
  uint8_t* int8_ = nullptr;  // 8-bit codes, int8_capacity_ of them while int8_on_
  size_t int8_stride_;       // bytes of a row there: its d codes, for inner product then its length
  bool int8_on_ = false;
  mutable std::atomic<bool> int8_used_{false};  // set by every thread that builds
  size_t capacity_ = 0;
  size_t int8_capacity_ = 0;  // tracked apart from capacity_: the blocks grow one after the other
  faiss::idx_t num_staged_ = 0;
  bool normalized_ = false;
  bool has_range_ = false;
  float lo_ = 0;
  float scale_ = 1;  // code = round((x - lo_) * scale_)
};

namespace hnsw_build_internal {
/// Squared L2 over 8-bit codes with the kernel of |level| ("scalar", "avx2", "avx512", "neon",
/// "dotprod"), one candidate and four at once. Returns false when this CPU lacks the level. For
/// tests.
bool L2U8WithLevel(const char* level, const uint8_t* q, const uint8_t* const* y, size_t d,
                   int64_t* one, int64_t* four);
}  // namespace hnsw_build_internal

}  // namespace tenann
