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

#include <cstddef>

namespace faiss {
struct Index;
struct IndexScalarQuantizer;
}  // namespace faiss

namespace tenann {

// A scalar quantizer code c decodes to x_j = o_j + s_j c_j, with s_j = vdiff_j / 255 (8-bit) or /
// 15 (4-bit) and o_j = vmin_j + 0.5 s_j; faiss decodes every component of every code it compares.
// Folded into the query once per query, each distance needs no decode:
//   inner product  sum_j q_j o_j + sum_j (q_j s_j) c_j
//   L2             sum_j z_j^2 - 2 sum_j (z_j s_j) c_j + sum_j s_j^2 c_j^2,  z_j = q_j - o_j
// The multipliers q_j s_j or z_j s_j are scaled to int16 and multiplied with the codes by int16
// multiply-adds; for L2 the last term is kept per stored code. One int16 scale serves every
// dimension only when the dimension weights s_j^2 are alike (the widest at most 16 times the
// median): otherwise 8-bit codes run float kernels with the same folding and 4-bit codes are left
// to faiss. Between two codes, as graph construction asks, both are decoded in registers. The
// values are faiss' up to float and int16 rounding; files are written as before.
//
// Swaps the storage of an HNSW index over QT_8bit or QT_4bit codes with L2 or inner product (under
// an IDMap or a PreTransform too) for a folded one, AVX-512 where the CPU has it, AVX2 otherwise.
// The codes are moved, not copied. Anything else is left as it is. Call it before the index can be
// searched by another thread: it replaces the storage object.
void FoldSqStorage(faiss::Index* index);

// A folded copy of `sq` that takes its codes, or nullptr when FoldSqStorage would leave it alone. A
// builder swaps it in after training and before adding, so the graph build compares codes through
// the folded kernels too.
faiss::IndexScalarQuantizer* MakeFoldedSq(faiss::IndexScalarQuantizer* sq);

// Memory a folded storage holds beyond its codes (per-dimension factors and, for L2, one float per
// code).
size_t FoldedSqExtraBytes(const faiss::Index* storage);

}  // namespace tenann
