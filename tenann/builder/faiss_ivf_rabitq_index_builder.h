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

#include "tenann/builder/faiss_index_builder.h"
#include "tenann/index/parameters.h"

namespace tenann {

/// Builds a faiss IVF-RaBitQ index: rows are rotated (padded to 128 or a multiple of 256
/// dimensions) and each is encoded by its residual to its list's centroid, one bit per rotated
/// dimension. The index is
///
///   IndexPreTransform [L2Norm for unnormalized cosine rows, BlockHadamardRotation]
///     -> IndexIVFRaBitQ (coarse quantizer: IndexFlat over the rotated space)
///
/// Rows are buffered until the first Flush(), as for IVF-SQ. Flush() trains the centroids, with
/// k-means or e-means, in the original space, on at most max_points_per_centroid finite rows per
/// list (as IndexIVF would), rotates them into the coarse quantizer, then rotates and encodes the
/// rows in batches.
/// It does not call IndexIVF::train: the RaBitQ encoder needs no training, and that would assign
/// every row and compute every residual only to discard them. Rows added after the first Flush()
/// are encoded into their lists directly.
class FaissIvfRaBitQIndexBuilder final : public FaissIndexBuilder {
 public:
  explicit FaissIvfRaBitQIndexBuilder(const IndexMeta& meta);
  ~FaissIvfRaBitQIndexBuilder() override;

  T_FORBID_COPY_AND_ASSIGN(FaissIvfRaBitQIndexBuilder);
  T_FORBID_MOVE(FaissIvfRaBitQIndexBuilder);

 protected:
  IndexRef InitIndex() override;

  // Trains the coarse quantizer, all there is to train.
  void TrainIndex(idx_t n, const float* x) override;
  // In batches: the transform chain makes a rotated copy of what it is given, with the padded
  // dimension.
  void AddToIndex(idx_t n, const float* x, const idx_t* ids) override;

 private:
  FaissIvfRaBitQIndexParams index_params_;
  FaissIvfRaBitQSearchParams search_params_;
};

}  // namespace tenann
