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

#include "tenann/searcher/ann_searcher.h"

namespace tenann {

class FaissHnswAnnSearcher : public AnnSearcher {
 public:
  explicit FaissHnswAnnSearcher(const IndexMeta& meta);
  virtual ~FaissHnswAnnSearcher();

  T_FORBID_MOVE(FaissHnswAnnSearcher);
  T_FORBID_COPY_AND_ASSIGN(FaissHnswAnnSearcher);

  /// ANN search interface, returns only the IDs of k nearest neighbors
  void AnnSearch(PrimitiveSeqView query_vector, int64_t k, int64_t* result_id,
                 const IdFilter* id_filter = nullptr) override;

  void AnnSearch(PrimitiveSeqView query_vector, int64_t k, int64_t* result_ids,
                 uint8_t* result_distances, const IdFilter* id_filter = nullptr) override;

  void RangeSearch(PrimitiveSeqView query_vector, float range, int64_t limit,
                   ResultOrder result_order, std::vector<int64_t>* result_ids,
                   std::vector<float>* result_distances,
                   const IdFilter* id_filter = nullptr) override;

 protected:
  void OnSearchParamItemChange(const std::string& key, const json& value) override;

  void OnSearchParamsChange(const json& value) override;

  void OnIndexLoaded() override;

 private:
  // For an inner-product search over RaBitQ codes, points *x, the transformed query, to a copy at
  // the length that suits the codes best, kept in *scaled, and returns by what it, and so the
  // scores, are multiplied. Otherwise leaves *x alone and returns 1.
  float ScaleRaBitQQuery(const float** x, std::vector<float>* scaled) const;

  FaissHnswSearchParams search_params_;
  const void* faiss_id_map_;
  const void* faiss_transform_;
  const void* faiss_hnsw_;
  MetricType physical_metric_ = MetricType::kL2Distance;
  // What the rows were encoded against when the storage is RaBitQ, else null.
  const float* rabitq_center_ = nullptr;
};

}  // namespace tenann
