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
// Derived from faiss/impl/PiPNN.cpp, faiss/impl/pipnn/HashPrune.cpp and faiss/utils/utils.cpp
// (find_duplicate_codes), with every distance on 8-bit codes of the rows:
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of the faiss source tree.

#include "tenann/index/internal/pipnn/pipnn_graph.h"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

#include "faiss/utils/random.h"
#include "tenann/index/internal/pipnn/omp_guard.h"
#include "tenann/index/internal/pipnn/partition.h"

namespace tenann {
namespace pipnn {

namespace {

double Seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// A 16-bit key that orders distances as their floats do, from the float's upper half (rounded):
// pool entries hold keys, not distances. -0 maps to +0 and NaN to +inf.
uint16_t DistanceKey(float v) {
  uint32_t u;
  memcpy(&u, &v, sizeof(u));
  if ((u & 0x7fffffffu) == 0) {
    u = 0;
  } else if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) {
    u = 0x7f800000u;
  }
  const uint16_t b = static_cast<uint16_t>((u + 0x8000) >> 16);
  return (b & 0x8000) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b | 0x8000);
}

// 16 floats per row: the projections of the row less |center| on kBucketBits Gaussian directions
// drawn from the seed, the rest 0. A bucket is the signs of a difference of two sketches, which
// what the rows have in common would leave little precision for.
std::unique_ptr<float[]> SketchRows(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                                    const float* center, int64_t seed, int threads) {
  std::vector<float> directions(size_t(kBucketBits) * d);
  faiss::float_randn(directions.data(), directions.size(), seed);
  std::vector<float> planes(d * 16, 0.f);  // transposed: 16 per dimension
  for (int i = 0; i < kBucketBits; i++) {
    for (size_t j = 0; j < d; j++) planes[j * 16 + i] = directions[size_t(i) * d + j];
  }
  std::unique_ptr<float[]> sketch(new float[n * 16]);
  std::vector<float> centered(size_t(threads) * d);  // a row per thread
#pragma omp parallel for schedule(static, 256) num_threads(threads)
  for (int64_t i = 0; i < int64_t(n); i++) {
    float* row = centered.data() + size_t(omp_get_thread_num()) * d;
    for (size_t j = 0; j < d; j++) row[j] = x[size_t(i) * d + j] - center[j];
    kernels.sketch_row(row, d, planes.data(), sketch.get() + size_t(i) * 16);
  }
  return sketch;
}

uint64_t HashRow(const float* row, size_t d) {
  uint64_t h = 0x9e3779b97f4a7c15ull;
  const size_t bytes = d * sizeof(float);
  const uint8_t* p = reinterpret_cast<const uint8_t*>(row);
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    uint64_t w;
    memcpy(&w, p + i, 8);
    h = (h ^ w) * 0xbf58476d1ce4e5b9ull;
    h ^= h >> 29;
  }
  uint64_t w = 0;
  memcpy(&w, p + i, bytes - i);
  h = (h ^ w) * 0x94d049bb133111ebull;
  return h ^ (h >> 31);
}

/// Rows with the same bytes: the graph is built over one of each, and the others (copies) are hung
/// behind it. Normalized zero vectors are the common case.
class Duplicates {
 public:
  Duplicates(const float* x, size_t n, size_t d, const std::vector<int>* levels, int threads) {
    std::vector<int32_t> first(n);
    const size_t distinct = FindFirstCopies(x, n, d, threads, first.data());
    if (distinct == n) return;
    const std::vector<int32_t> head = ChooseHeads(first, distinct, levels);
    slot_of_.resize(n);
    for (size_t i = 0; i < n; i++) {
      if (head[first[i]] != int32_t(i)) continue;
      slot_of_[i] = int32_t(ids_.size());
      ids_.push_back(int32_t(i));
    }
    for (size_t i = 0; i < n; i++) slot_of_[i] = slot_of_[head[first[i]]];
  }

  /// The rows the graph is built over, ascending; empty if all rows differ.
  const std::vector<int32_t>& ids() const { return ids_; }
  /// The pool of each row, or null if every row has its own.
  const int32_t* slot_of() const { return slot_of_.empty() ? nullptr : slot_of_.data(); }
  size_t num_slots(size_t n) const { return slot_of_.empty() ? n : ids_.size(); }
  int32_t id(size_t slot) const { return slot_of_.empty() ? int32_t(slot) : ids_[slot]; }

  /// Empties the links of the copies and returns next_copy; consumes ids().
  std::vector<int32_t> LinkCopies(int32_t* links, size_t degree) {
    std::vector<int32_t> next(slot_of_.size(), -1);
    const std::vector<int32_t> ids(ids_);
    for (size_t i = 0; i < next.size(); i++) {
      int32_t& tail = ids_[slot_of_[i]];
      if (ids[slot_of_[i]] != int32_t(i)) {
        std::fill(links + i * degree, links + (i + 1) * degree, -1);
        next[tail] = int32_t(i);
        tail = int32_t(i);
      }
    }
    return next;
  }

 private:
  // By the first row of a content: the row that stands for it (see LayerParams::levels), the first
  // one where levels don't matter or are equal.
  static std::vector<int32_t> ChooseHeads(const std::vector<int32_t>& first, size_t distinct,
                                          const std::vector<int>* levels) {
    std::vector<int32_t> head(first);
    if (levels == nullptr) return head;
    std::vector<int32_t> rows(first.size(), 0);
    size_t with_many = 0;
    for (int32_t f : first) with_many += ++rows[f] == kManyCopies + 2;
    const int sign = with_many > distinct / 2 ? -1 : 1;
    for (size_t i = 0; i < first.size(); i++) {
      int32_t& h = head[first[i]];
      if (rows[first[i]] <= kManyCopies + 1) continue;
      if (sign * (*levels)[i] < sign * (*levels)[h]) h = int32_t(i);
    }
    return head;
  }

  // first[i]: the lowest row with the bytes of row i. Returns the number of distinct rows. Rows are
  // bucketed by a hash and each bucket is sorted by (hash, id), so equal rows meet in id order.
  static size_t FindFirstCopies(const float* x, size_t n, size_t d, int threads, int32_t* first) {
    constexpr size_t kBuckets = size_t(1) << 16;
    std::vector<uint64_t> hash(n);
    std::vector<size_t> lims(kBuckets + 1, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
    for (int64_t i = 0; i < int64_t(n); i++) hash[i] = HashRow(x + size_t(i) * d, d);
    for (size_t i = 0; i < n; i++) lims[(hash[i] >> 48) + 1]++;
    for (size_t b = 0; b < kBuckets; b++) lims[b + 1] += lims[b];
    std::vector<int32_t> order(n);
    {
      std::vector<size_t> cursor(lims.begin(), lims.end() - 1);
      for (size_t i = 0; i < n; i++)
        order[cursor[hash[i] >> 48]++] = int32_t(i);  // ids ascend inside a bucket
    }
    size_t distinct = 0;
    const size_t row_bytes = d * sizeof(float);
#pragma omp parallel for schedule(dynamic, 64) num_threads(threads) reduction(+ : distinct)
    for (int64_t b = 0; b < int64_t(kBuckets); b++) {
      int32_t* begin = order.data() + lims[b];
      int32_t* end = order.data() + lims[b + 1];
      std::stable_sort(begin, end, [&](int32_t a, int32_t c) { return hash[a] < hash[c]; });
      const int32_t* group = begin;
      for (const int32_t* r = begin; r < end; r++) {
        if (hash[*r] != hash[*group]) group = r;
        const int32_t* q = group;
        while (q < r && memcmp(x + size_t(*q) * d, x + size_t(*r) * d, row_bytes) != 0) q++;
        first[*r] = *q;
        distinct += q == r;
      }
    }
    return distinct;
  }

  std::vector<int32_t> ids_;
  std::vector<int32_t> slot_of_;
};

// The median distance, in code steps, of pairs of distinct rows drawn at random (with a fixed
// seed: the same rows give the same answer). Where it is a handful of steps most rows have nearly
// the same codes: unit rows with their length in one coordinate, say, under one range for every
// dimension. On the one dataset of that kind it was tried on, the batch graph left 6% to 99% of
// the rows out of reach of the entry point.
double MedianPairSteps(const Rows8& rows, const Duplicates& dup, size_t distinct) {
  constexpr size_t kPairs = 4096;
  faiss::SplitMix64RandomGenerator rng(20261226);
  std::vector<int64_t> squared(kPairs);
  for (int64_t& out : squared) {
    const size_t a = rng.next() % distinct;
    size_t b = rng.next() % (distinct - 1);
    if (b >= a) b++;
    const int8_t* qa = rows.row(dup.id(a));
    const int8_t* qb = rows.row(dup.id(b));
    int64_t sum = 0;
    for (size_t j = 0; j < rows.stride; j++) {
      const int diff = int(qa[j]) - int(qb[j]);
      sum += diff * diff;
    }
    out = sum;
  }
  std::nth_element(squared.begin(), squared.begin() + kPairs / 2, squared.end());
  return std::sqrt(double(squared[kPairs / 2]));
}

// The standard deviation of the lengths of the rows over their mean. Zero rows are left out: every
// product with one is 0, whatever the other row. Not a number if a value is not finite. Summed in
// chunks, for the same result whatever the thread count.
double LengthSpread(const float* x, size_t n, size_t d, int threads) {
  constexpr size_t kChunkRows = 4096;
  struct Sums {
    double count = 0, sum = 0, squares = 0;
  };
  std::vector<Sums> chunks((n + kChunkRows - 1) / kChunkRows);
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t c = 0; c < int64_t(chunks.size()); c++) {
    Sums sums;
    for (size_t i = size_t(c) * kChunkRows; i < std::min(n, (size_t(c) + 1) * kChunkRows); i++) {
      const float* row = x + i * d;
      double square = 0;
#pragma omp simd reduction(+ : square)
      for (size_t j = 0; j < d; j++) square += double(row[j]) * row[j];
      if (square == 0) continue;
      sums.count += 1;
      sums.sum += std::sqrt(square);
      sums.squares += square;
    }
    chunks[c] = sums;
  }
  Sums all;
  for (const Sums& c : chunks) {
    all.count += c.count;
    all.sum += c.sum;
    all.squares += c.squares;
  }
  if (all.count == 0) return 0;
  const double mean = all.sum / all.count, variance = all.squares / all.count - mean * mean;
  return std::sqrt(variance < 0 ? 0 : variance) / mean;
}

/// What a thread keeps between blocks.
struct BlockScratch {
  Scratch kernel;
  std::vector<int32_t> nn_idx, nn_dist;
  std::vector<uint16_t> nn_key, nn_rev_key;  // nn_rev_key: inner product only
};

// Orders the candidates of a pool: the first kFirstNeighbors rows of a block before the others,
// whatever their distances. A key gives up a bit for that: the sign by L2, where no key has one,
// and the lowest by inner product.
uint16_t RankedKey(uint16_t key, bool past_first, bool has_sign) {
  return uint16_t((has_sign ? key >> 1 : key & 0x7fff) | (past_first ? 0x8000 : 0));
}

// The k nearest rows of every row of a block, with the keys their distances have in the pools. The
// ones past the first `first` only fill slots that would stay empty.
//
// A key keeps 8 significant bits, 7 by inner product, so what it is taken from must be small for
// close rows. An inner product distance is taken less the one of the pool's row to itself: the
// order within the pool stays, and the two ends of a link get a key each.
void BlockKnn(const Int8Kernels& kernels, const Rows8& rows, const int32_t* ids, size_t s, int k,
              int first, BlockScratch* sc) {
  sc->nn_idx.resize(s * k);
  sc->nn_dist.resize(s * k);
  sc->nn_key.resize(s * k);
  kernels.block_knn(rows, ids, s, k, &sc->kernel, sc->nn_idx.data(), sc->nn_dist.data());
  if (rows.ip_term == nullptr) {
    for (size_t t = 0; t < s * k; t++) {
      sc->nn_key[t] = RankedKey(DistanceKey(float(sc->nn_dist[t]) * rows.inv_scale2),
                                int(t % k) >= first, false);
    }
    return;
  }
  sc->nn_rev_key.resize(s * k);
  const auto to_itself = [&](int32_t id) {
    return 2 * (int64_t(rows.ip_term[id]) - rows.norm[id]);
  };
  for (size_t i = 0; i < s; i++) {
    const int64_t self = to_itself(ids[i]);
    for (size_t t = i * k; t < (i + 1) * k && sc->nn_idx[t] >= 0; t++) {
      const int64_t dist = sc->nn_dist[t], other = to_itself(ids[sc->nn_idx[t]]);
      const bool past_first = t - i * k >= size_t(first);
      sc->nn_key[t] =
          RankedKey(DistanceKey(float(dist - self) * rows.inv_scale2), past_first, true);
      sc->nn_rev_key[t] =
          RankedKey(DistanceKey(float(dist - other) * rows.inv_scale2), past_first, true);
    }
  }
}

// Every row and each of its block neighbors enter each other's pool. What a pool ends up with does
// not depend on the order of the offers, so neither on which thread visits which block.
void OfferToPools(const Int8Kernels& kernels, const int32_t* ids, size_t s, int k,
                  const float* sketch, const PoolTable& pools, BlockScratch* sc) {
  // By L2 a link has the same key at both ends.
  const uint16_t* rev_key = sc->nn_rev_key.empty() ? sc->nn_key.data() : sc->nn_rev_key.data();
  kernels.offer_block(ids, s, k, sc->nn_idx.data(), sc->nn_key.data(), rev_key, sketch,
                      (1u << kBucketBits) - 1, pools, &sc->kernel);
}

// HNSW's neighbor selection over every pool, into the row's links. Pools are freed chunk by chunk
// as they go.
void PrunePools(const Int8Kernels& kernels, const Rows8& rows, const Duplicates& dup, int degree,
                int threads, PoolTable* pools, int32_t* links) {
  for (size_t c = 0; c < pools->num_chunks(); c++) {
    OmpGuard guard;
#pragma omp parallel num_threads(threads)
    {
      std::unique_ptr<Scratch> scratch;
#pragma omp for schedule(dynamic, 64)
      for (int64_t slot = int64_t(pools->chunk_begin(c)); slot < int64_t(pools->chunk_end(c));
           slot++) {
        guard.Run([&] {
          if (scratch == nullptr) scratch = std::make_unique<Scratch>();
          const Pool8 pool = pools->pool(size_t(slot));
          const int32_t row = dup.id(size_t(slot));
          kernels.prune(rows, row, pool.id, *pool.count, degree, scratch.get(),
                        links + size_t(row) * degree);
        });
      }
    }
    guard.Rethrow();
    pools->FreeChunk(c);
  }
}

// Each row fills its free slots with the rows that link it, lowest id first, skipping rows it
// already links: what HNSW's reverse links give when rows are inserted in id order. Slots still
// free go to the copies of those rows, which would link it as well: one copy of each, then the
// next, up to kManyCopies of the same row. A search that takes in the row meets them without a
// detour over the row they are copies of. A row with copies leaves its last slot to them. Rows that
// link it and found no slot are listed with its copies, a quarter of the slots of each: a content
// that many rows link has room for more of them than one row.
void AddBacklinks(int threads, LayerGraph* g) {
  const size_t n = g->n, R = size_t(g->degree);
  int32_t* links = g->links.get();
  std::vector<char> is_copy(n, 0);
  for (int32_t c : g->next_copy) {
    if (c >= 0) is_copy[c] = 1;
  }
  constexpr uint32_t kNone = 0xffffffffu;
  constexpr int32_t kSpreadCopies = 64;
  // The copies of each row that has any.
  std::vector<int32_t> copies(g->next_copy.size(), 0);
  for (size_t i = 0; i < copies.size(); i++) {
    if (is_copy[i]) continue;
    for (int32_t c = g->next_copy[i]; c >= 0; c = g->next_copy[c]) copies[i]++;
  }
  // The sources of every row, grouped by target.
  std::vector<uint64_t> off(n + 1, 0);
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t s = 0; s < int64_t(n); s++) {
    for (size_t j = 0; j < R && links[s * R + j] >= 0; j++) {
      __atomic_fetch_add(&off[links[s * R + j] + 1], 1, __ATOMIC_RELAXED);
    }
  }
  for (size_t t = 0; t < n; t++) off[t + 1] += off[t];
  std::vector<uint64_t> pos(off.begin(), off.end() - 1);
  std::unique_ptr<uint32_t[]> src(new uint32_t[off[n]]);
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t s = 0; s < int64_t(n); s++) {
    for (size_t j = 0; j < R && links[s * R + j] >= 0; j++) {
      src[__atomic_fetch_add(&pos[links[s * R + j]], 1, __ATOMIC_RELAXED)] = uint32_t(s);
    }
  }
#pragma omp parallel for schedule(dynamic, 4096) num_threads(threads)
  for (int64_t t = 0; t < int64_t(n); t++) {
    if (is_copy[t]) continue;
    int32_t* row = links + t * R;
    size_t pruned = 0;
    while (pruned < R && row[pruned] >= 0) pruned++;
    size_t len = pruned;
    int32_t copy = g->next_copy.empty() ? -1 : g->next_copy[t];
    const size_t room = copy >= 0 ? R - 1 : R;
    if (len < room || copy >= 0) std::sort(&src[off[t]], &src[off[t]] + (off[t + 1] - off[t]));
    size_t listed = 0;
    for (uint64_t k = off[t]; k < off[t + 1] && (len < room || copy >= 0); k++) {
      const int32_t s = int32_t(src[k]);
      if (std::find(row, row + pruned, s) != row + pruned) continue;
      if (len < room) {
        row[len++] = s;
        continue;
      }
      if (R / 4 == 0) break;
      links[size_t(copy) * R + listed++] = s;
      if (listed == R / 4) {
        copy = g->next_copy[copy];
        listed = 0;
      }
    }
    if (g->next_copy.empty() || len >= room) continue;
    // From here on src holds the last copy taken of each source, or the source. Of many copies the
    // rows take different ones, each starting elsewhere among the first kSpreadCopies.
    for (uint64_t k = off[t]; k < off[t + 1]; k++) {
      const int32_t many = copies[src[k]];
      if (many <= kManyCopies) continue;
      for (uint64_t skip = (uint64_t(t) + k - off[t]) % std::min(many, kSpreadCopies); skip > 0;
           skip--) {
        src[k] = uint32_t(g->next_copy[src[k]]);
      }
    }
    for (int round = 0; round < kManyCopies && len < room; round++) {
      const size_t before = len;
      for (uint64_t k = off[t]; k < off[t + 1] && len < room; k++) {
        if (src[k] == kNone) continue;
        const int32_t next = g->next_copy[src[k]];
        src[k] = next < 0 ? kNone : uint32_t(next);
        if (next >= 0) row[len++] = next;
      }
      if (len == before) break;
    }
  }
}

}  // namespace

LayerResult BuildLayer(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                       const LayerParams& params, LayerGraph* out, LayerStats* stats,
                       Rows8* codes) {
  const int threads = params.threads, degree = params.degree;
  out->n = n;
  out->degree = degree;
  // Rows are written by the prune and by LinkCopies.
  out->links.reset(new int32_t[n * size_t(degree)]);
  double t0 = Seconds();
  if (params.inner_product && params.check_rows) {
    stats->length_spread = LengthSpread(x, n, d, threads);
    if (stats->length_spread > kMaxLengthSpread) return LayerResult::kUnevenLengths;
  }

  // Rows with the same content share a pool, and one of them stands for all. A single distinct row
  // has nothing to link.
  Duplicates dup(x, n, d, params.levels, threads);
  const size_t distinct = dup.num_slots(n);
  stats->copies = n - distinct;
  if (distinct < 2) {
    std::fill_n(out->links.get(), n * size_t(degree), -1);
    out->next_copy = dup.LinkCopies(out->links.get(), size_t(degree));
    return LayerResult::kBuilt;
  }

  Rows8 rows;
  if (!EncodeRows(kernels, x, n, d, dup.ids(), threads, &rows)) {
    return LayerResult::kUnencodableRows;
  }
  if (params.inner_product && !UseInnerProduct(x, threads, &rows)) {
    return LayerResult::kUnencodableRows;
  }
  if (params.check_rows) {
    stats->pair_steps = MedianPairSteps(rows, dup, distinct);
    if (stats->pair_steps < kMinPairSteps) return LayerResult::kCoarseCodes;
  }
  std::unique_ptr<float[]> sketch =
      SketchRows(kernels, x, n, d, rows.center.get(), params.seed, threads);
  stats->encode_s = Seconds() - t0;
  t0 = Seconds();

  // Rows that fit one block are compared all to all, and each offers a pool's worth of neighbors.
  PoolTable pools(distinct, params.candidates, dup.slot_of(), threads);
  const bool one_block = distinct <= kMaxBlockRows;
  const int k = one_block ? params.candidates
                          : std::clamp(5 * params.candidates / (params.top_fanout * kSecondFanout),
                                       kMinBlockNeighbors, kMaxBlockNeighbors);
  const int first = one_block ? k : kFirstNeighbors;
  std::vector<BlockScratch> scratch(threads);
  PartitionStats partition;
  PartitionIntoBlocks(
      rows, kernels, dup.ids(), params.top_fanout, MixSeed(uint64_t(params.seed), 0), threads,
      [&](const int32_t* ids, size_t s, int thread) {
        BlockKnn(kernels, rows, ids, s, k, first, &scratch[thread]);
        OfferToPools(kernels, ids, s, k, sketch.get(), pools, &scratch[thread]);
      },
      &partition);
  std::vector<BlockScratch>().swap(scratch);
  sketch.reset();
  stats->blocks = partition.blocks;
  stats->block_rows = partition.block_rows;
  stats->blocks_s = Seconds() - t0;
  t0 = Seconds();

  PrunePools(kernels, rows, dup, degree, threads, &pools, out->links.get());
  out->next_copy = dup.LinkCopies(out->links.get(), size_t(degree));
  stats->prune_s = Seconds() - t0;
  t0 = Seconds();

  AddBacklinks(threads, out);
  stats->backlinks_s = Seconds() - t0;
  if (codes != nullptr) *codes = std::move(rows);
  return LayerResult::kBuilt;
}

}  // namespace pipnn
}  // namespace tenann
