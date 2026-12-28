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

#pragma once

#include <cstddef>
#include <cstdint>

#include "tenann/index/internal/pipnn/int8_rows.h"
#include "tenann/index/internal/pipnn/pipnn_graph.h"

namespace faiss {
struct HNSW;
}  // namespace faiss

namespace tenann {
namespace pipnn {

/// Up to this many rows the first-level groups of the partition, a quarter of the rows each on
/// average, already fit a block: the second level never splits and a row is in a third of the
/// blocks it was asked to be in. The build is left to HNSW insertion.
constexpr size_t kMinRows = 4096;
/// Integer distances are 32 bits: 255^2 per dimension.
constexpr size_t kMaxDim = 32768;
/// The top level's fan-out is a third of this, and a split has 4 centers per fan-out, 1000 at most.
constexpr int kMaxFanout = 255;
/// Rows are out of reach in groups that are cut off from the rest, or alone, as no row links them.
/// Groups are a sign that the blocks don't connect the data, inside its bulk too: the batch graph
/// is given up when more than one row in this many is in such a group. On 86 data sets with 1.6% to
/// 3.1% of the rows out of reach, recall after the repair was more than 3 points under insertion's
/// on 24 of the 31 where they were in groups, and on none of the 55 where they were alone.
constexpr size_t kMaxUnreachedShare = 64;
/// Rows that are alone only need a link. The repair makes one at a time, each at the cost of an
/// insertion, on one thread: up to one row in this many, which is half the time of insertion on 16
/// threads.
constexpr size_t kMaxUnreachedAloneShare = 32;

/// The least share of a sample of rows that a search of the finished graph has to find. On 12
/// datasets it is 87% and more, in the sparsest graphs (M 12) too; insertion's finds under half on
/// some. A graph that finds fewer has gone wrong in a way the other checks don't know.
constexpr double kMinFoundShare = 0.5;

struct HnswPipnnParams {
  /// Three times the top-level fan-out: a multiple of 3, 3..kMaxFanout. A row is in that many
  /// blocks at most, and in fewer the smaller the value: first-level groups that fit a block
  /// already are not split 3 ways again (67 blocks at 72 and 41 at 48, but 6.1 at 12 and 2.4 at 6,
  /// on 100,000 rows).
  int fanout = 0;
  /// Candidate pool per row, 1..kMaxCandidates.
  int candidates = 0;
  int threads = 1;
  /// The index compares rows by inner product instead of L2.
  bool inner_product = false;
  /// Below this share of rows found the graph is given up; for tests to change.
  double min_found_share = kMinFoundShare;
};

struct HnswPipnnStats {
  /// The rows of the sample, the share of them that is out of reach when only the sample is built,
  /// and the seconds that took; 0 where there were too few rows to sample.
  size_t sampled_rows = 0;
  double sample_unreached = 0;
  double sample_s = 0;
  LayerStats level0;
  double upper_levels_s = 0;
  double repair_s = 0;
  /// Rows a level-0 walk from its start missed before the repair, without copies that hang behind
  /// such a row. The start is the entry point, or a row of the bulk when the entry point sits in a
  /// small group cut off from the rest.
  size_t unreached_rows = 0;
  /// Row repairs made, over all rounds: a row still out of reach after a round counts again.
  size_t repaired_rows = 0;
  /// Rows the walk still misses after the last round.
  size_t unreached_after_repair = 0;
  /// The share of a sample of rows that a search of the finished graph finds.
  double found_share = 0;
};

enum class HnswPipnnResult {
  kBuilt,
  /// A value that is not finite, a value range with no width, every row the same, or inner products
  /// out of range.
  kUnencodableRows,
  /// Half of the row pairs are under kMinPairSteps code steps apart: the codes can't rank
  /// neighbors.
  kCoarseCodes,
  /// Inner product, and the lengths of the rows spread more than kMaxLengthSpread.
  kUnevenLengths,
  /// Too many rows were unreachable after the batch build (kMaxUnreachedShare,
  /// kMaxUnreachedAloneShare), or still after the repair; or a sample of the rows showed beforehand
  /// that it would be so.
  kTooManyUnreached,
  /// A search of the finished graph found less than kMinFoundShare of a sample of rows.
  kRowsNotFound,
};

/// Builds a whole HNSW graph over n rows of d floats in one batch. `graph` comes in empty, with the
/// index's degrees, efConstruction (how wide the insertions into the upper levels and the repair
/// search) and level generator, and goes out as HNSW insertion would leave it: the levels insertion
/// would draw, the links of every level, the entry point. Of rows with the same content only one is
/// above level 0.
///
/// Rows are compared by squared L2, right for L2 rows and for unit rows of a cosine index, or by
/// inner product. Steps: levels -> level 0 by BuildLayer (degree 2M), with links between the rows
/// that most others link -> each upper level by
/// InsertLayer over its rows (degree M), whose level-1 links go on level 0 too where slots are free
/// -> rows unreachable from the entry point linked by an HNSW search. An entry point inside a small
/// group of rows cut off from the rest is no measure of the graph: the walk then starts from a row
/// that reaches the bulk, which also becomes the entry point if it is on the top level, and the
/// small group is repaired.
/// Deterministic for any thread count. Anything but kBuilt leaves `graph` to be thrown away, for
/// the caller to build by insertion; the checks that can end it cost a fraction of an insertion
/// build. Throws std::bad_alloc when memory runs out.
HnswPipnnResult BuildHnswGraph(const Int8Kernels& kernels, const float* x, size_t n, size_t d,
                               const HnswPipnnParams& params, faiss::HNSW* graph,
                               HnswPipnnStats* stats);

}  // namespace pipnn
}  // namespace tenann
