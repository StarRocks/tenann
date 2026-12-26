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
// Derived from faiss/impl/pipnn/Partition.h:
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of the faiss source tree.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "tenann/index/internal/pipnn/int8_rows.h"

namespace tenann {
namespace pipnn {

/// A block holds at most this many rows; a smaller group of rows is not split further.
constexpr size_t kMaxBlockRows = 1024;
/// Groups under this many rows are merged with others of the same split, up to a block.
constexpr size_t kMinBlockRows = 256;
/// A split draws this fraction of its rows as centers, at most kMaxCenters.
constexpr float kCenterFraction = 0.01f;
constexpr size_t kMaxCenters = 1000;
/// Every row of a first-level group goes to its nearest 3 centers of the second level, and to 1
/// from there on.
constexpr int kSecondFanout = 3;

struct PartitionStats {
  size_t blocks = 0;
  size_t block_rows = 0;  // rows over all blocks: a row counts once per block it is in
};

/// Called once per block with its sorted, unique row ids (s <= kMaxBlockRows), from several threads
/// at once; `thread` is the calling thread's index below the partition's thread count. `ids` is
/// valid during the call only.
using BlockVisitor = std::function<void(const int32_t* ids, size_t s, int thread)>;

/// Splits the rows `ids` (sorted; all rows of `rows` if empty) into overlapping blocks and visits
/// every block. A split draws random rows as centers and sends each row to its nearest centers:
/// `top_fanout` of them at the first level, kSecondFanout at the second, one below. The blocks
/// depend on the rows and the seed only, not on the thread count. An exception of the visitor is
/// rethrown with some blocks unvisited.
void PartitionIntoBlocks(const Rows8& rows, const Int8Kernels& kernels,
                         const std::vector<int32_t>& ids, int top_fanout, uint64_t seed,
                         int threads, const BlockVisitor& on_block, PartitionStats* stats);

/// A seed derived from (a, b); for a fixed a, distinct b give distinct results.
uint64_t MixSeed(uint64_t a, uint64_t b);

}  // namespace pipnn
}  // namespace tenann
