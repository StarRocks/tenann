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

/// An IndexHNSW with the IndexPreTransform and the IDMap that may wrap it. A builder changes the
/// HNSW directly, below the wrappers; this keeps what they know of it in step: the row count and
/// ids, the trained flag and the dimension. Owns nothing.
class HnswLayers {
 public:
  /// Puts |hnsw| under an L2Norm transform and an IDMap, as faiss' index factory does.
  static std::unique_ptr<faiss::Index> Wrap(std::unique_ptr<faiss::IndexHNSW> hnsw, bool l2_norm,
                                            bool id_map);

  /// Throws unless |index| is an HNSW index, one that |common_params| describe if given.
  explicit HnswLayers(faiss::Index* index, const VectorIndexCommonParams* common_params = nullptr);

  /// The outermost index. ReplaceStorage() may change it.
  faiss::Index* root() const { return root_; }
  faiss::IndexHNSW* hnsw() const { return hnsw_; }
  bool has_row_ids() const { return id_map_ != nullptr; }
  bool has_transform() const { return transform_ != nullptr; }
  /// Whether an L2Norm is all the rows go through above the HNSW.
  bool only_normalizes() const;

  /// Room for the ids of |n| more rows: RowsAdded() does not throw for them then.
  void ReserveRowIds(size_t n);
  /// Call after |n| rows joined the HNSW. Their ids start at row_ids[first]; without an IDMap they
  /// are not looked at.
  void RowsAdded(const std::vector<faiss::idx_t>& row_ids, size_t first, size_t n);

  /// Deletes the HNSW's storage and puts |storage| in its place, whose rows went through
  /// |transform|, if given, after the transforms above. The index is not changed when this throws.
  void ReplaceStorage(std::unique_ptr<faiss::Index> storage,
                      std::unique_ptr<faiss::VectorTransform> transform, bool trained);

 private:
  faiss::Index* root_;
  faiss::IndexIDMap* id_map_;
  faiss::IndexPreTransform* transform_;
  faiss::IndexHNSW* hnsw_;
};

}  // namespace tenann
