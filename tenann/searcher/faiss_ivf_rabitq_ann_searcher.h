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

#include "tenann/index/parameters.h"
#include "tenann/searcher/ann_searcher.h"

namespace tenann {

/// Searches an IVF-RaBitQ index. The query goes through the index's transform chain here, one
/// vector outside any OpenMP region, then the IVF is searched directly. Distances are RaBitQ
/// estimates, so the caller is expected to re-rank the candidates on the original vectors.
class FaissIvfRaBitQAnnSearcher final : public AnnSearcher {
 public:
  explicit FaissIvfRaBitQAnnSearcher(const IndexMeta& meta);
  ~FaissIvfRaBitQAnnSearcher() override;

  T_FORBID_MOVE(FaissIvfRaBitQAnnSearcher);
  T_FORBID_COPY_AND_ASSIGN(FaissIvfRaBitQAnnSearcher);

  void AnnSearch(PrimitiveSeqView query_vector, int64_t k, int64_t* result_ids,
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
  // The query in the IVF's space: normalized when the index expects it, then transformed. The
  // result points into one of the two buffers.
  const float* TransformQuery(PrimitiveSeqView query_vector, std::vector<float>* normalized,
                              std::vector<float>* transformed) const;

  struct ProbedLists {
    std::vector<int64_t> ids;
    std::vector<float> distances;
  };
  // Finds the `nprobe` lists nearest to the transformed query *x. For inner product it then points
  // *x to the query at the length that suits their codes best, kept in *scaled, and returns by what
  // it, and so the scores, are multiplied; otherwise 1.
  float ProbeLists(const float** x, size_t nprobe, ProbedLists* probed,
                   std::vector<float>* scaled) const;

  FaissIvfRaBitQSearchParams search_params_;
  MetricType physical_metric_ = MetricType::kL2Distance;
  // Owned by the loaded index.
  const void* faiss_transform_ = nullptr;
  const void* faiss_ivf_ = nullptr;
};

}  // namespace tenann
