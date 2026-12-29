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

// Distances over an 8-bit scalar quantizer, as faiss computes them, decode every component of every code
// they compare: x_j = o_j + s_j c_j, with s_j = vdiff_j / 255 and o_j = vmin_j + 0.5 s_j. Folded into the
// query once per search, each distance reads the raw codes, the same value up to float rounding:
//   inner product  bias + sum_j (q_j s_j) c_j, with bias = sum_j q_j o_j
//   L2             sum_j (z_j - s_j c_j)^2, with z_j = q_j - o_j
// Under inner product, where the dimension weights s_j^2 are alike (the widest at most 16 times the median), the
// multipliers q_j s_j are scaled to int16 and multiplied with the codes by int16 multiply-adds, the same value up
// to that rounding. L2 keeps the float kernels. Code ranges beyond 1e12, or non-finite ones, are left to faiss.
// 4-bit codes (s_j = vdiff_j / 15) fold too, through int16 kernels only, under inner product and L2; L2 takes
// sum_j z_j^2 - 2 sum_j (z_j s_j) c_j + sum_j s_j^2 c_j^2, the last term kept per stored code. Where the weights are
// not alike, 4-bit codes are left to faiss.
// Between two codes, as graph construction asks, both are decoded in registers.
//
// Swaps the storage of an HNSW index over QT_8bit or QT_4bit codes and inner product or L2 (under an IDMap or a
// PreTransform too) for one whose distance computer does that: on x86 with AVX-512 where the CPU has it, AVX2
// otherwise; on arm64 with the byte dot products where the CPU has them, NEON otherwise.
// The codes are moved, not copied. Anything else is left as it is. Call it before the index can be searched
// by another thread: it replaces the storage object.
void FoldSq8Storage(faiss::Index* index);

// A folded copy of `sq` that takes its codes, or nullptr when FoldSq8Storage would leave it alone. A builder swaps
// it in after training and before adding, so the graph build compares codes through the folded kernels too.
faiss::IndexScalarQuantizer* MakeFoldedSq(faiss::IndexScalarQuantizer* sq);

// Memory a folded storage holds beyond its codes (per-dimension factors and, for 4-bit L2, one float per code).
size_t FoldedSqExtraBytes(const faiss::Index* storage);

}  // namespace tenann
