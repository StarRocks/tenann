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

#include "faiss/IndexIVF.h"

namespace tenann {

// Whether faiss::SuperKMeans can train the coarse centroids of |ivf| on |n| rows with |threads|
// OpenMP threads, faster than the Lloyd k-means that IndexIVF::train runs and in no more memory.
// |rows_are_scratch|: the rows are a copy SuperKMeans may overwrite.
bool UseSuperKMeans(const faiss::IndexIVF& ivf, faiss::idx_t n, int threads, bool rows_are_scratch);

// Trains the coarse centroids of |index| (an IVF index, possibly under an IndexPreTransform) with
// faiss::SuperKMeans when UseSuperKMeans holds, and fills the quantizer with them, so that the
// index->train(n, x) the caller runs next keeps them and only trains the encoder. Returns false and
// leaves the index untouched otherwise.
bool TrainIvfCentroidsWithSuperKMeans(faiss::Index* index, faiss::idx_t n, const float* x);

}  // namespace tenann
