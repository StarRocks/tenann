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
//
// The candidate pool keeps faiss's HashPrune rules and the prune faiss's robust_prune rule
// (faiss/impl/pipnn, faiss/impl/PiPNN.cpp):
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of the faiss source tree.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

namespace tenann {
namespace pipnn {

/// Rows as signed integer codes for the PiPNN graph build, where every distance is squared L2
/// between two stored rows. One scale serves all dimensions, so an integer distance is the float
/// one times scale^2 up to rounding. The codes are of the rows less one row, `center`, which stands
/// in their middle: a row taken from all rows leaves every distance as it is, and the code range
/// is not spent on what the rows have in common. A row also carries what every distance to it
/// needs: the sum of its squared codes and the sum of its codes.
struct Rows8 {
  size_t n = 0, d = 0;
  size_t stride = 0;  // bytes per row: d padded with zeros to what the kernels read at once
  std::unique_ptr<float[]> center;  // d: the row the codes are taken around
  std::unique_ptr<int8_t[]> codes;  // n * stride
  std::unique_ptr<int32_t[]> norm;  // sum of q^2
  std::unique_ptr<int32_t[]> sum;   // sum of q
  float inv_scale2 = 1;             // integer distance to the float one

  const int8_t* row(size_t i) const { return codes.get() + i * stride; }
};

/// A 64-byte aligned buffer that grows and never shrinks; growing drops its contents.
class AlignedBuffer {
 public:
  AlignedBuffer() = default;
  ~AlignedBuffer() { free(p_); }
  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  template <class T>
  T* Get(size_t bytes) {
    if (bytes > capacity_) {
      free(p_);
      capacity_ = 0;
      const size_t rounded = (bytes + 63) / 64 * 64;
      p_ = aligned_alloc(64, rounded);
      if (p_ == nullptr) throw std::bad_alloc();
      capacity_ = rounded;
    }
    return static_cast<T*>(p_);
  }
  template <class T>
  const T* data() const {
    return static_cast<const T*>(p_);
  }

 private:
  void* p_ = nullptr;
  size_t capacity_ = 0;
};

/// The centers of one split, packed for Int8Kernels::assign_centers.
struct Centers8 {
  size_t count = 0;
  AlignedBuffer panels;
  std::vector<int32_t>
      corr;  // per center, the terms of its distances that do not depend on the row
};

/// One row's candidate pool: up to 255 candidates in no order, at most one per bucket, as arrays of
/// `capacity`. *farthest caches the slot of the largest (key, id), kNoFarthest when unknown.
struct Pool8 {
  uint16_t* bucket;
  uint16_t* key;
  int32_t* id;
  uint8_t* count;
  uint8_t* farthest;
  int capacity;
};
constexpr uint8_t kNoFarthest = 0xff;

/// The pools of all rows of a build and one lock byte per pool. Rows whose content repeats an
/// earlier row have no pool of their own: `slot_of` maps a row id to its pool, or is null when
/// every row has one.
class PoolTable {
 public:
  /// Rows are allocated, and freed after their prune, in chunks of this many pools.
  static constexpr size_t kChunkPools = size_t(1) << 20;

  PoolTable(size_t pools, int capacity, const int32_t* slot_of, int threads);

  size_t size() const { return pools_; }
  int capacity() const { return capacity_; }
  size_t num_chunks() const { return chunks_.size(); }
  size_t chunk_begin(size_t c) const { return c * kChunkPools; }
  size_t chunk_end(size_t c) const {
    return c + 1 == chunks_.size() ? pools_ : (c + 1) * kChunkPools;
  }
  void FreeChunk(size_t c) { chunks_[c].reset(); }

  Pool8 pool(size_t slot) const {
    const size_t c = slot / kChunkPools, off = slot - c * kChunkPools;
    const size_t np = chunk_end(c) - chunk_begin(c);
    uint8_t* base = chunks_[c].get();
    uint16_t* h = reinterpret_cast<uint16_t*>(base + off * capacity_ * 8);
    uint8_t* counts = base + np * capacity_ * 8;
    return Pool8{h,
                 h + capacity_,
                 reinterpret_cast<int32_t*>(h + 2 * capacity_),
                 counts + off,
                 counts + np + off,
                 capacity_};
  }
  size_t slot(int32_t id) const { return slot_of_ != nullptr ? size_t(slot_of_[id]) : size_t(id); }
  Pool8 PoolOf(int32_t id) const { return pool(slot(id)); }
  std::atomic<uint8_t>* LockOf(int32_t id) const { return locks_.get() + slot(id); }

 private:
  size_t pools_;
  int capacity_;
  const int32_t* slot_of_;
  std::vector<std::unique_ptr<uint8_t[]>> chunks_;
  std::unique_ptr<std::atomic<uint8_t>[]> locks_;
};

/// Buffers a thread keeps across kernel calls.
struct Scratch {
  AlignedBuffer panel, unsigned_rows;
  std::vector<const int8_t*> rows;
  std::vector<int32_t> thr, corr, norm;  // block k-NN: per row
  std::vector<int32_t> top_dist,
      top_idx;                        // center assignment: the nearest centers of a batch of rows
  std::vector<int32_t> dx, selected;  // prune
  std::vector<int> order;
  std::vector<int32_t> rev_off,
      rev_src;  // pool offers: the links of a block grouped by their target
  std::vector<uint16_t> rev_key;
  std::vector<float> sketch;
};

/// The kernels of one instruction set. A kernel is called from one thread with that thread's
/// Scratch.
struct Int8Kernels {
  const char* name;
  /// 8, or 7 (codes -63..63) where the byte multiply-add of the instruction set would overflow
  /// on 8.
  int bits;
  size_t (*stride)(size_t d);

  /// Codes of one row, round((x - center - mid) * scale) clipped to the code range, with their
  /// norm and sum; center has d values. False if a value of the row is not finite.
  bool (*encode_row)(const float* x, const float* center, size_t d, size_t stride, float mid,
                     float scale, int8_t* code, int32_t* norm, int32_t* sum);

  /// The k nearest rows of each row of a block (s rows, k each): positions in the block by
  /// (distance, position), -1 past the block's size, and their integer distances.
  void (*block_knn)(const Rows8& r, const int32_t* ids, size_t s, int k, Scratch* sc,
                    int32_t* nn_idx, int32_t* nn_dist);

  void (*pack_centers)(const Rows8& r, const int32_t* centers, size_t count, Centers8* out);
  /// The f nearest centers of each of S rows, nearest first, as positions in the packed centers (S
  /// * f).
  void (*assign_centers)(const Rows8& r, const int32_t* ids, size_t S, const Centers8& c, int f,
                         Scratch* sc, uint16_t* out);

  /// HNSW's neighbor selection for row x over cand[0..l): candidates by (distance, id); one is kept
  /// unless it is closer to a kept one than to x. Writes at most R ids to out, -1 padded.
  void (*prune)(const Rows8& r, int32_t x, const int32_t* cand, size_t l, int R, Scratch* sc,
                int32_t* out);

  /// Offers one candidate to a pool: the smaller (key, id) wins its bucket, and a full pool drops
  /// its largest.
  void (*offer)(const Pool8& pool, int32_t cand, uint16_t bucket, uint16_t key);
  /// Offers every link of a block's k-NN lists to the pools of both its ends; each pool is locked
  /// once per block. A candidate's bucket is the sign pattern of its sketch minus the pool row's
  /// (16 floats per row, by row id).
  void (*offer_block)(const int32_t* ids, size_t s, int k, const int32_t* nn_idx,
                      const uint16_t* nn_key, const float* sketch, unsigned bucket_mask,
                      const PoolTable& table, Scratch* sc);

  /// out[i] = sum over j of x[j] * planes[j * 16 + i]. The same code at every level, so that the
  /// buckets of a row do not depend on the CPU.
  void (*sketch_row)(const float* x, size_t d, const float* planes, float* out);
};

/// The kernels of `level` ("avx512vnni" or "avx2"), or null when this CPU lacks it.
const Int8Kernels* KernelsFor(const char* level);
/// The best kernels this CPU has, or null: without AVX2 and FMA there is no PiPNN build.
const Int8Kernels* BestKernels();
/// Tests: makes BestKernels() return KernelsFor(level), or null for "none"; nullptr restores the
/// choice by CPU.
void ForceKernelLevelForTest(const char* level);

/// The center of a table is, in every dimension, the median of the means of its chunks of this
/// many rows: the mean row, but for rows with values far off, which move a mean and not this.
constexpr size_t kCenterChunkRows = 256;

/// The code range is what all rows but about one in this many need.
constexpr size_t kClippedRowShare = 256;

/// Encodes n rows of d floats less their center row. One range serves all dimensions: what is left
/// of all rows but one in kClippedRowShare, and a 5% margin; the values of the other rows outside
/// it are clipped. The share is one of rows, not of values: a value per row is a small share of the
/// values of a wide row, and can be all that tells the row apart. `ids` are the rows the range is
/// taken from, all if empty: a row repeated many times counts once. The same codes for any thread
/// count. Returns false, leaving `out` unusable, when a value is not finite, or the range is not
/// finite or has no width.
bool EncodeRows(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                const std::vector<int32_t>& ids, int threads, Rows8* out);

namespace internal {
const Int8Kernels* Avx512VnniKernels();
const Int8Kernels* Avx2Kernels();
// Shared by both levels.
void SketchRowAvx2(const float* x, size_t d, const float* planes, float* out);
}  // namespace internal

}  // namespace pipnn
}  // namespace tenann
