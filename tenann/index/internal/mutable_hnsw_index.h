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
#include <memory>
#include <vector>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexPreTransform.h"
#include "tenann/index/parameters.h"

namespace tenann {

/// An HNSW index as a whole, for a builder to change: a faiss::IndexHNSW, which holds the graph and
/// the rows or their codes, and the faiss indexes that may be around it, an IDMap for the row ids
/// and an IndexPreTransform that normalizes or rotates the rows.
///
/// Rows are added to the IndexHNSW directly. The usual faiss way is to add them to the outermost
/// index, but then the L2Norm transform makes a normalized copy of them all. The indexes around the
/// IndexHNSW don't learn of the rows then, so every change made here is also made known to them:
/// row counts, row ids, trained flags, dimension. Does not own the faiss index.
class MutableHnswIndex {
 public:
  /// Throws unless |index| is an HNSW index, one that |common_params| describe if given.
  explicit MutableHnswIndex(faiss::Index* index,
                            const VectorIndexCommonParams* common_params = nullptr);

  /// The outermost index. ReplaceStorage() may change it.
  faiss::Index* root() const { return root_; }
  faiss::IndexHNSW* hnsw() const { return hnsw_; }
  bool has_row_ids() const { return id_map_ != nullptr; }
  bool has_transform() const { return transform_ != nullptr; }
  /// Whether an L2Norm is all the rows go through above the HNSW.
  bool only_normalizes() const;

  /// Room for the ids of |n| more rows: adding them does not throw for their ids then.
  void ReserveRowIds(size_t n);

  /// Adds |n| rows, transformed already, to the storage and inserts them into the graph. Their ids
  /// start at row_ids[first]; without an IDMap they are not looked at.
  void AddRows(faiss::idx_t n, const float* rows, const std::vector<faiss::idx_t>& row_ids,
               size_t first);
  /// Takes |graph|, built elsewhere over all the rows the storage holds. The last |n| of them are
  /// new to the index, with the ids |row_ids|.
  void AdoptGraph(faiss::idx_t n, faiss::HNSW&& graph, const std::vector<faiss::idx_t>& row_ids);

  /// Deletes the HNSW's storage and puts |storage| in its place, whose rows went through
  /// |transform|, if given, after the transforms above. The index is not changed when this throws.
  void ReplaceStorage(std::unique_ptr<faiss::Index> storage,
                      std::unique_ptr<faiss::VectorTransform> transform, bool trained);

 private:
  // Tells the indexes around the IndexHNSW of the |n| rows that joined it last.
  void UpdateOuterIndexes(faiss::idx_t n, const std::vector<faiss::idx_t>& row_ids, size_t first);

  faiss::Index* root_;
  faiss::IndexIDMap* id_map_;
  faiss::IndexPreTransform* transform_;
  faiss::IndexHNSW* hnsw_;
};

}  // namespace tenann
