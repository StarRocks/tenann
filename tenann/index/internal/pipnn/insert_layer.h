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
#include <vector>

#include "tenann/index/internal/pipnn/int8_rows.h"
#include "tenann/index/internal/pipnn/pipnn_graph.h"

namespace tenann {
namespace pipnn {

struct InsertParams {
  /// Most links a row gets.
  int degree = 0;
  /// Rows a search for neighbors keeps: HNSW's efConstruction.
  int ef = 0;
  int threads = 1;
};

/// Builds the links of one layer over distinct rows, given as codes, the way HNSW insertion builds
/// a level: a row searches the graph so far for its nearest rows, keeps those HNSW's selection rule
/// keeps, and is linked back by them. For the upper levels, where a search takes one step at a time
/// toward its query: rows inserted while there are few link rows far apart, and these links lead a
/// search from one group of rows to another. The candidates of a block are all from one group.
///
/// `order` holds every row once, in the order of insertion; searches start from the first. Rows
/// next to each other in it should have nothing in common: where they come in groups, a group's
/// rows arrive together and miss each other. Rows are inserted in batches, an eighth of the rows
/// before them at most: a batch searches the graph as it was before the batch, in parallel, and its
/// links are added in a fixed order. The same rows and parameters give the same links whatever the
/// thread count.
void InsertLayer(const Int8Kernels& kernels, const Rows8& rows, const std::vector<int32_t>& order,
                 const InsertParams& params, LayerGraph* out);

/// The link lists of a graph over all rows: `degree` slots per row, -1 padded, wherever they lie.
struct LinkLists {
  int32_t* links = nullptr;
  /// Where the list of a row begins, or null if the lists follow one another.
  const size_t* offsets = nullptr;
  int degree = 0;

  int32_t* of(size_t row) const {
    return links + (offsets != nullptr ? offsets[row] : row * size_t(degree));
  }
};

/// Links `ids`, rows of a graph that a walk from `entry` does not reach, to rows it does, the way
/// InsertLayer links a batch: all of them search the graph as it is, in parallel, and their links
/// are added in a fixed order. They keep the links they have; the new ones go into free slots.
/// `unreached` are all rows out of reach.
void LinkRows(const Int8Kernels& kernels, const Rows8& rows, const std::vector<int32_t>& ids,
              const std::vector<int32_t>& unreached, int32_t entry, int ef, int threads,
              const LinkLists& graph);

}  // namespace pipnn
}  // namespace tenann
