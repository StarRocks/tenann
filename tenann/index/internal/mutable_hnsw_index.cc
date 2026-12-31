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

#include "tenann/index/internal/mutable_hnsw_index.h"

#include <tuple>
#include <utility>

#include "faiss/VectorTransform.h"
#include "tenann/index/internal/faiss_index_util.h"

namespace tenann {

MutableHnswIndex::MutableHnswIndex(faiss::Index* index,
                                   const VectorIndexCommonParams* common_params)
    : root_(index) {
  std::tie(id_map_, transform_, hnsw_) =
      faiss_util::CheckAndUnpackHnswMutable(index, common_params);
}

bool MutableHnswIndex::only_normalizes() const {
  return transform_ != nullptr && transform_->chain.size() == 1 &&
         dynamic_cast<const faiss::NormalizationTransform*>(transform_->chain[0]) != nullptr;
}

void MutableHnswIndex::ReserveRowIds(size_t n) {
  if (id_map_ != nullptr) id_map_->id_map.reserve(id_map_->id_map.size() + n);
}

void MutableHnswIndex::AddRows(faiss::idx_t n, const float* rows,
                               const std::vector<faiss::idx_t>& row_ids, size_t first) {
  hnsw_->add(n, rows);
  UpdateOuterIndexes(n, row_ids, first);
}

void MutableHnswIndex::AdoptGraph(faiss::idx_t n, faiss::HNSW&& graph,
                                  const std::vector<faiss::idx_t>& row_ids) {
  hnsw_->ntotal = hnsw_->storage->ntotal;
  hnsw_->hnsw = std::move(graph);
  UpdateOuterIndexes(n, row_ids, 0);
}

void MutableHnswIndex::UpdateOuterIndexes(faiss::idx_t n, const std::vector<faiss::idx_t>& row_ids,
                                          size_t first) {
  if (transform_ != nullptr) transform_->ntotal = hnsw_->ntotal;
  if (id_map_ != nullptr) {
    const auto begin = row_ids.begin() + first;
    id_map_->id_map.insert(id_map_->id_map.end(), begin, begin + n);
    id_map_->ntotal = hnsw_->ntotal;
  }
}

void MutableHnswIndex::ReplaceStorage(std::unique_ptr<faiss::Index> storage,
                                      std::unique_ptr<faiss::VectorTransform> transform,
                                      bool trained) {
  std::unique_ptr<faiss::IndexPreTransform> added;
  if (transform != nullptr) {
    if (transform_ == nullptr) added = std::make_unique<faiss::IndexPreTransform>();
    auto& chain = added != nullptr ? added->chain : transform_->chain;
    chain.reserve(chain.size() + 1);
  }

  // No throw from here on.
  if (added != nullptr) {
    added->d = hnsw_->d;  // still that of the rows; the storage may have padded them
    added->metric_type = hnsw_->metric_type;
    added->ntotal = hnsw_->ntotal;
    added->own_fields = true;
    added->index = hnsw_;
    transform_ = added.release();
    if (id_map_ != nullptr) {
      id_map_->index = transform_;
    } else {
      root_ = transform_;
    }
  }
  if (transform != nullptr) transform_->chain.push_back(transform.release());

  delete hnsw_->storage;
  hnsw_->storage = storage.release();
  hnsw_->d = hnsw_->storage->d;
  hnsw_->is_trained = trained;
  if (transform_ != nullptr) transform_->is_trained = trained;
  if (id_map_ != nullptr) id_map_->is_trained = trained;
}

}  // namespace tenann
