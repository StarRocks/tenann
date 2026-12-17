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

namespace faiss {
struct Index;
}

namespace tenann {

// Inner product over an 8-bit scalar quantizer, as faiss computes it, decodes every component of every code
// it compares: x_j = vmin_j + vdiff_j (c_j + 0.5) / 255, then multiplies by the query. Folded into the query
// once per search -- q'_j = q_j vdiff_j / 255, bias = sum_j q_j (vmin_j + 0.5 vdiff_j / 255) -- each distance
// is bias + sum_j q'_j c_j: a dot product of the raw codes, the same value up to float rounding.
//
// Swaps the storage of an HNSW index over QT_8bit codes and inner product (under an IDMap or a PreTransform
// too) for one whose distance computer does that, AVX-512 where the CPU has it, AVX2 otherwise. The codes
// are moved, not copied. Anything else is left as it is. Call it before the index can be searched by
// another thread: it replaces the storage object.
void FoldSq8Storage(faiss::Index* index);

}  // namespace tenann
