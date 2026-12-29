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

#include "faiss/Index.h"
#include "tenann/builder/centroid_training_stats.h"

namespace tenann {

// Trains an IVF index, alone or under a pre-transform, as its train() does, except that with
// emeans_epochs > 0 e-means trains the coarse centroids when it can run on the rows. `cosine`:
// the rows are compared by cosine, so e-means runs its spherical variant on both backends; over
// inner product the centroids stay at unit length, over l2 they are the means of their rows.
CentroidTrainingStats TrainIvfIndex(faiss::Index* index, faiss::idx_t n, const float* x,
                                    int emeans_epochs, bool cosine);

}  // namespace tenann
