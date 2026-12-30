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

#include <cstdint>
#include <string>

// Present when IndexBuilder has graph_build_info().
#define TENANN_HAS_GRAPH_BUILD_INFO 1

namespace tenann {

/// How a builder's last Flush() built the graph of its index, for the caller to log. Builders of
/// indexes without a graph leave it at its defaults.
struct GraphBuildInfo {
  enum class Method {
    kNone,       // no graph, or no rows to build one over
    kInsertion,  // row by row
    kPipnn,      // all rows in one batch
  };

  /// Why a requested PiPNN build was left to insertion.
  enum class PipnnSkip {
    /// PiPNN built the graph, or was not requested.
    kNone,
    /// Fewer rows than pipnn_min_rows, or than the 4096 the partition needs.
    kTooFewRows,
    /// Rows of a cosine index that are not known to be unit rows.
    kMetric,
    /// No AVX2 and FMA; on arm64, no byte dot products (Armv8.2).
    kCpu,
    /// A storage the builder can't stage rows in, more than 32768 dimensions, or more rows than a
    /// 32-bit row id counts.
    kStorage,
    /// Rows added to an index that has a graph already.
    kNotFirstBuild,
    /// A value that is not finite, rows that are all the same, a value range with no width, or
    /// inner products beyond 32 bits of code steps.
    kUnencodableRows,
    /// The temporary memory of the batch build could not be allocated.
    kNoMemory,
    /// The rows are too close together for the 8-bit codes the batch build compares: half of the
    /// row pairs are under 32 code steps apart (median_pair_steps), where the rows of the datasets
    /// it was tested on are 90 to 1200 apart. Found before the batch build starts.
    kCoarseCodes,
    /// After the batch build more than 1 row in 32 could not be reached from the entry point
    /// (unreached_rows), or more than 1 in 64 in groups that are cut off from the rest; linking
    /// them
    /// one at a time would cost more than insertion, or not be enough. Or more than 1 row in 8 of a
    /// sample could not when only the sample was built (sample_unreached): then the batch build has
    /// not started.
    kUnreachedRows,
    /// Searches of the finished graph for a sample of its rows found fewer than half of them
    /// (found_share).
    kRowsNotFound,
    /// Inner product: the lengths of the rows spread more than 20% (length_spread). The nearest
    /// rows are then the longest ones, not close ones, which is what the batch build looks for.
    kUnevenLengths,
  };

  Method method = Method::kNone;
  /// Both pipnn_fanout and pipnn_candidates were given.
  bool pipnn_requested = false;
  PipnnSkip pipnn_skip = PipnnSkip::kNone;

  /// Rows this Flush() built the graph over, and the seconds it took before it wrote the index:
  /// the graph, a batch build that was given up, and for SQ and PQ training the quantizer and
  /// encoding the rows. Insertion: without the batches that Add() built.
  int64_t rows = 0;
  double build_seconds = 0;

  // The rest is set where a PiPNN build started, whether it built the graph or gave up on the way.
  /// As used: within 3..255 and rounded to a multiple of 3.
  int fanout = 0;
  /// As used: within 1..255.
  int candidates = 0;
  /// "avx512vnni" or, on arm64, "dotprod" (8-bit codes), or "avx512bw" or "avx2" (7-bit codes, the
  /// same graph).
  const char* kernel = "";
  /// The median distance of two rows in code steps.
  double median_pair_steps = 0;
  /// Inner product: the standard deviation of the rows' lengths over their mean, all-zero rows not
  /// counted; 0 otherwise.
  double length_spread = 0;
  double blocks_per_row = 0;
  /// Rows with the content of another row, linked behind that one.
  int64_t repeated_rows = 0;
  /// The share of a sample of the rows that is out of reach when only the sample is built, which
  /// comes before the batch build; 0 where the rows are too few to sample.
  double sample_unreached = 0;
  /// Rows a walk over the bottom level missed after the batch build, before the repair. The walk
  /// starts at the entry point, or at a row of the bulk when the entry point sits in a small group
  /// of rows cut off from the rest.
  int64_t unreached_rows = 0;
  /// Rows the repair linked, over its rounds: one row of each group that is cut off, and a row
  /// still out of reach after a round is linked again and counts again.
  int64_t repaired_rows = 0;
  /// Rows the walk still misses after the repair.
  int64_t unreached_after_repair = 0;
  /// The share of a sample of rows that a search of the finished graph found, before the graph was
  /// taken; 0 where it did not come to that.
  double found_share = 0;
  /// Seconds of the batch build, and of its steps (level 0 unless named otherwise): the sample,
  /// with all steps of its own; codes, bucket
  /// sketches and repeated rows; partition, k-NN inside the blocks and candidate pools; neighbor
  /// selection; backlinks; the levels above 0; the walk and the repair.
  double pipnn_seconds = 0;
  double sample_seconds = 0;
  double encode_seconds = 0;
  double blocks_seconds = 0;
  double prune_seconds = 0;
  double backlinks_seconds = 0;
  double upper_levels_seconds = 0;
  double repair_seconds = 0;

  static const char* MethodName(Method method);
  static const char* PipnnSkipName(PipnnSkip skip);
  /// One line for a log.
  std::string ToString() const;
};

}  // namespace tenann
