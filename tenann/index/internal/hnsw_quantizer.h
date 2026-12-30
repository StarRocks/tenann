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

#include "faiss/Index.h"
#include "faiss/VectorTransform.h"
#include "tenann/index/parameters.h"

namespace tenann {

/// The storage an HNSW index is searched on, and the transform its rows went through on top of
/// those the index has already, or null.
struct HnswCodes {
  std::unique_ptr<faiss::Index> storage;
  std::unique_ptr<faiss::VectorTransform> transform;
};

/// What sets the quantizers of an HNSW index apart while it is built: Flat, SQ, PQ and RaBitQ.
/// Holds no state of a build.
class HnswQuantizer {
 public:
  /// Throws when |index_params| are not valid for the quantizer they name. |metric| is the one the
  /// rows are compared by.
  static std::unique_ptr<HnswQuantizer> Create(const VectorIndexCommonParams& common_params,
                                               const FaissHnswIndexParams& index_params,
                                               faiss::MetricType metric);
  HnswQuantizer(const VectorIndexCommonParams& common_params,
                const FaissHnswIndexParams& index_params, faiss::MetricType metric)
      : common_params_(common_params), index_params_(index_params), metric_(metric) {}
  virtual ~HnswQuantizer() = default;

  /// See FaissHnswIndexBuilder::GetMinTrainRows().
  virtual size_t MinTrainRows() const { return 0; }
  /// Whether the graph is built comparing codes. Otherwise it is built on the float rows, and the
  /// codes then take their place. If true, Train() must not return a transform: insertion hands the
  /// rows to the storage's add() as they are, not to Encode().
  virtual bool BuildsGraphOnCodes() const { return false; }
  /// Whether rows can be inserted into an index that holds codes.
  virtual bool CanInsertIntoCodes() const { return true; }

  /// The empty index: an IndexHNSW under the L2Norm transform and the IDMap it needs. It may come
  /// without a storage.
  virtual std::unique_ptr<faiss::Index> CreateIndex(bool use_custom_row_id) const;

  /// Trains on the rows and returns the storage for their codes, still empty, or a null one when
  /// the index keeps the float rows. |storage| is what CreateIndex() made. Without rows nothing is
  /// trained.
  virtual HnswCodes Train(std::unique_ptr<faiss::Index> storage, faiss::idx_t n,
                          const float* rows) const = 0;
  /// Encodes the |n| > 0 rows into what Train() returned. Called once, with all of them.
  virtual void Encode(HnswCodes* codes, faiss::idx_t n, const float* rows) const;

 protected:
  const VectorIndexCommonParams common_params_;
  const FaissHnswIndexParams index_params_;
  const faiss::MetricType metric_;
};

}  // namespace tenann
