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
// Derived from faiss/impl/PiPNN.h (PiPNN: Rubel et al., arXiv:2602.21247):
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of the faiss source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "tenann/index/internal/pipnn/int8_rows.h"

namespace tenann {
namespace pipnn {

/// Each row offers its nearest rows of every block it is in to the candidate pools. Of the first
/// kFirstNeighbors the pools keep the nearest per direction. More of these would replace candidates
/// in other directions by nearer ones and make the graph sparser. But where the nearest rows of a
/// row are much the same from block to block, as in data of few inner dimensions, they leave slots
/// empty, the more the larger the pool is for the number of blocks. The rows after the first ones
/// take these slots and no others: between kMinBlockNeighbors and kMaxBlockNeighbors rows are
/// offered in all, five for every slot a block has to fill.
constexpr int kFirstNeighbors = 4;
constexpr int kMinBlockNeighbors = 6;
constexpr int kMaxBlockNeighbors = 8;
/// A pool keeps one candidate per bucket; a bucket is the sign pattern of this many random
/// projections of the candidate minus the pool's row.
constexpr int kBucketBits = 12;
constexpr int kMaxCandidates = 255;
/// Rounding to codes leaves the squared distance of two rows D code steps apart off by about
/// 0.8 / D of itself. Near neighbors are several times closer than rows drawn at random, so half
/// of the random pairs must be at least this many steps apart for the codes to rank neighbors: 2.5%
/// off at 32 steps, 10% for neighbors 4 times closer.
constexpr int kMinPairSteps = 32;
/// Inner product: the most the lengths of the rows may spread (standard deviation over mean) for a
/// batch build. The neighbors of a row by inner product are close to it while all rows are about as
/// long; where lengths differ a lot they are the longest rows, wherever those lie, and no block of
/// close rows holds them. On 7 datasets with spreads up to 4.4% recall is within 1.1 points of
/// insertion's or above it. At 17.5% (GloVe, 200 dimensions) it is up to 1.3 points under at M 16
/// and 2.8 at M 32, for 47% to 74% less build CPU with SQ8. At 20.1% (GloVe, 100 dimensions) it is
/// up to 2.9 points under, or too many rows are out of reach; at 28% (GIST) most are.
constexpr double kMaxLengthSpread = 0.2;

/// Rows with the same content are all as far from a query as one another: a search that comes by
/// one takes in every copy it can reach before any row farther off, and ends once they fill its
/// result list. On an upper level a content with more copies than this draws in searches that only
/// pass by: with 220 zero rows among 110,000 a sixth of all queries ended there. The number is
/// under HNSW's default list of 16.
constexpr int kManyCopies = 10;

struct LayerParams {
  /// Most links a row gets.
  int degree = 0;
  /// Centers a row joins at the first level of the partition: a third of its blocks.
  int top_fanout = 0;
  /// Pool size, 1..kMaxCandidates.
  int candidates = 0;
  /// The rows are compared by inner product, the larger the closer, instead of L2.
  bool inner_product = false;
  /// Give up when the codes are too coarse for the rows (kMinPairSteps), or the rows too uneven in
  /// length for inner product (kMaxLengthSpread).
  bool check_rows = false;
  int64_t seed = 0;
  int threads = 1;
  /// The levels of the rows in the HNSW, if one row of a content is to stand for all on the upper
  /// levels too. Of a content with more than kManyCopies copies it is one on the lowest level or,
  /// where most contents are such and the upper levels need them, one on the highest.
  const std::vector<int>* levels = nullptr;
};

/// The links of one layer: `degree` slots per row, -1 padded. A row's pruned links come first, then
/// the rows that link it. Of rows with the same content one has such a list; next_copy chains the
/// others, its copies, behind it. The list of a copy holds rows that link the content and found no
/// slot with that one: degree / 4 at most.
struct LayerGraph {
  size_t n = 0;
  int degree = 0;
  std::unique_ptr<int32_t[]> links;
  /// The next row with the same content, or -1; empty if all rows differ.
  std::vector<int32_t> next_copy;
};

struct LayerStats {
  double encode_s = 0;  // codes, sketches, repeated rows
  double blocks_s = 0;  // partition, block k-NN, candidate pools
  double prune_s = 0;
  double backlinks_s = 0;
  size_t blocks = 0;
  /// Rows over all blocks: divided by the rows, the blocks a row is in.
  size_t block_rows = 0;
  /// Rows with the content of another row that stands for them.
  size_t copies = 0;
  /// The median distance of two rows in code steps, where it was checked.
  double pair_steps = 0;
  /// Inner product: the spread of the rows' lengths, where it was checked.
  double length_spread = 0;
};

enum class LayerResult {
  kBuilt,
  // A value that is not finite, a value range with no width, or inner products out of range.
  kUnencodableRows,
  kCoarseCodes,    // half of the row pairs are under kMinPairSteps code steps apart
  kUnevenLengths,  // the lengths of the rows spread more than kMaxLengthSpread
};

/// Builds the links of one layer over n rows of d floats, compared by squared L2 or by inner
/// product on integer codes of the rows (taken around a row in their middle: a shift of all rows by
/// one vector changes no L2 distance, and an inner product by a term per row): encode -> partition
/// into overlapping blocks -> k-NN inside each block -> a candidate pool per row -> HNSW's neighbor
/// selection over each pool -> backlinks into the free slots. The same rows and parameters give the
/// same links whatever the thread count. Anything but kBuilt leaves `out` unusable.
/// `codes`, if given, receives the codes of all rows for the layers above.
LayerResult BuildLayer(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                       const LayerParams& params, LayerGraph* out, LayerStats* stats,
                       Rows8* codes = nullptr);

}  // namespace pipnn
}  // namespace tenann
