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
#include <cstdint>

namespace tenann {

// The distances over folded queries (sq8_fold.h) of one instruction set. A kernel for four codes returns what the one
// for a single code returns for each of them, up to float rounding.
struct FoldKernels {
  const char* name;

  // 8-bit codes. d is a multiple of 16.
  // sum_j q_j c_j
  float (*dot)(const uint8_t* c, const float* q, size_t d);
  void (*dot_x4)(const uint8_t* const* c, const float* q, size_t d, float* out);
  // sum_j (z_j - s_j c_j)^2
  float (*l2)(const uint8_t* c, const float* z, const float* sc, size_t d);
  void (*l2_x4)(const uint8_t* const* c, const float* z, const float* sc, size_t d, float* out);
  // Between two codes: L2 sum_j (s_j (c_j - c'_j))^2; inner product sum_j (o_j + s_j c_j) (o_j + s_j c'_j).
  float (*l2_sym)(const uint8_t* c1, const uint8_t* c2, const float* sc, size_t d);
  float (*ip_sym)(const uint8_t* c1, const uint8_t* c2, const float* sc, const float* off, size_t d);
  // sum_j a_j c_j with a_j int16, at most 32767 and 2^31 / (2 * 255 * ceil(d / 16)) in size.
  float (*dot_i16)(const uint8_t* c, const int16_t* a, size_t d);
  void (*dot_i16_x4)(const uint8_t* const* c, const int16_t* a, size_t d, float* out);

  // 4-bit codes. Byte k holds dimension 2k in its low nibble and 2k + 1 in its high nibble (faiss' Codec4bit). What
  // goes with a dimension is kept split into the even and the odd ones, so each nibble meets its multiplier where it
  // lies, with no interleaving. half = d / 2 is a multiple of 16.
  // sum_j a_j c_j with a_j int16, at most 32767 and 2^31 / (4 * 15 * ceil(d / 32)) in size.
  float (*dot_4bit)(const uint8_t* c, const int16_t* ae, const int16_t* ao, size_t half);
  void (*dot_4bit_x4)(const uint8_t* const* c, const int16_t* ae, const int16_t* ao, size_t half, float* out);
  // sum_j s_j^2 c_j^2
  float (*norm_4bit)(const uint8_t* c, const float* se, const float* so, size_t half);
  // Between two codes, as for 8 bits.
  float (*sym_4bit)(const uint8_t* c1, const uint8_t* c2, const float* se, const float* so, const float* oe,
                    const float* oo, size_t half, bool l2);
};

// The best kernels this CPU has for codes of `bits` (8 or 4) and d dimensions, or nullptr.
const FoldKernels* PickFoldKernels(int bits, size_t d);

// The kernels of `level` ("avx2", "avx512", "neon", "dotprod"), or nullptr when this CPU lacks it. For tests.
const FoldKernels* FoldKernelsOf(const char* level);

}  // namespace tenann
