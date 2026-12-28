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

#include "tenann/builder/graph_build_info.h"

#include <algorithm>
#include <cstdio>

namespace tenann {

const char* GraphBuildInfo::MethodName(Method method) {
  switch (method) {
    case Method::kInsertion:
      return "insertion";
    case Method::kPipnn:
      return "pipnn";
    case Method::kNone:
    default:
      return "none";
  }
}

const char* GraphBuildInfo::PipnnSkipName(PipnnSkip skip) {
  switch (skip) {
    case PipnnSkip::kTooFewRows:
      return "too_few_rows";
    case PipnnSkip::kMetric:
      return "metric";
    case PipnnSkip::kCpu:
      return "cpu";
    case PipnnSkip::kStorage:
      return "storage";
    case PipnnSkip::kNotFirstBuild:
      return "not_first_build";
    case PipnnSkip::kUnencodableRows:
      return "unencodable_rows";
    case PipnnSkip::kNoMemory:
      return "no_memory";
    case PipnnSkip::kCoarseCodes:
      return "coarse_codes";
    case PipnnSkip::kUnreachedRows:
      return "unreached_rows";
    case PipnnSkip::kRowsNotFound:
      return "rows_not_found";
    case PipnnSkip::kUnevenLengths:
      return "uneven_lengths";
    case PipnnSkip::kNone:
    default:
      return "none";
  }
}

std::string GraphBuildInfo::ToString() const {
  char buf[768];
  // snprintf returns what it would have written: never more than the buffer holds is appended.
  auto written = [&](int len) {
    return static_cast<size_t>(std::min(std::max(len, 0), static_cast<int>(sizeof(buf)) - 1));
  };
  std::string out(
      buf, written(snprintf(buf, sizeof(buf), "graph_build=%s rows=%lld build_s=%.3f",
                            MethodName(method), static_cast<long long>(rows), build_seconds)));
  if (pipnn_requested && method != Method::kPipnn) {
    out += std::string(" pipnn_skip=") + PipnnSkipName(pipnn_skip);
  }
  if (fanout > 0) {
    out.append(
        buf, written(snprintf(
                 buf, sizeof(buf),
                 " fanout=%d candidates=%d kernel=%s median_pair_steps=%.1f length_spread=%.3f "
                 "blocks_per_row=%.1f "
                 "repeated_rows=%lld sample_unreached=%.3f unreached_rows=%lld repaired_rows=%lld "
                 "unreached_after_repair=%lld found_share=%.3f pipnn_s=%.3f sample_s=%.3f "
                 "encode_s=%.3f blocks_s=%.3f "
                 "prune_s=%.3f backlinks_s=%.3f upper_levels_s=%.3f repair_s=%.3f",
                 fanout, candidates, kernel, median_pair_steps, length_spread, blocks_per_row,
                 static_cast<long long>(repeated_rows), sample_unreached,
                 static_cast<long long>(unreached_rows), static_cast<long long>(repaired_rows),
                 static_cast<long long>(unreached_after_repair), found_share, pipnn_seconds,
                 sample_seconds, encode_seconds, blocks_seconds, prune_seconds, backlinks_seconds,
                 upper_levels_seconds, repair_seconds)));
  }
  return out;
}

}  // namespace tenann
