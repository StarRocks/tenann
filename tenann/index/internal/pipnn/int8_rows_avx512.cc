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

// The PiPNN kernels with AVX-512 VNNI on 8-bit codes (-128..127): vpdpbusd multiplies and adds up
// in 32 bits. The rest of the kernels is in int8_rows_avx512.h.

#include "tenann/index/internal/pipnn/int8_rows.h"

#if defined(__x86_64__)

#include <immintrin.h>

#include <cstring>

#define PIPNN_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))

namespace tenann {
namespace pipnn {
namespace {

constexpr int kMinCode = -128, kMaxCode = 127, kOffset = 128;

size_t Stride(size_t d) { return (d + 3) / 4 * 4; }

inline __mmask64 Tail64(size_t bytes) { return bytes >= 64 ? ~0ull : (1ull << bytes) - 1; }

PIPNN_AVX512 inline __m512i AddDot(__m512i s, __m512i u, __m512i q) {
  return _mm512_dpbusd_epi32(s, u, q);
}

template <int MR>
PIPNN_AVX512 void Tile(const int8_t* const* a, const uint8_t* panel, size_t G, __m512i (*acc)[3]) {
  __m512i s[MR][3];
#pragma GCC unroll 8
  for (int r = 0; r < MR; r++) s[r][0] = s[r][1] = s[r][2] = _mm512_setzero_si512();
  const int8_t* p[MR];
#pragma GCC unroll 8
  for (int r = 0; r < MR; r++) p[r] = a[r];
  for (size_t g = 0; g < G; g++) {
    const __m512i b0 = _mm512_load_si512(panel + g * 192);
    const __m512i b1 = _mm512_load_si512(panel + g * 192 + 64);
    const __m512i b2 = _mm512_load_si512(panel + g * 192 + 128);
#pragma GCC unroll 8
    for (int r = 0; r < MR; r++) {
      int32_t w;
      memcpy(&w, p[r] + g * 4, 4);
      const __m512i q = _mm512_set1_epi32(w);
      s[r][0] = _mm512_dpbusd_epi32(s[r][0], b0, q);
      s[r][1] = _mm512_dpbusd_epi32(s[r][1], b1, q);
      s[r][2] = _mm512_dpbusd_epi32(s[r][2], b2, q);
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < MR; r++) {
    acc[r][0] = s[r][0];
    acc[r][1] = s[r][1];
    acc[r][2] = s[r][2];
  }
}

template <int M>
PIPNN_AVX512 inline void RowDots(const int8_t* a, const int8_t* const* b, size_t stride,
                                 __m512i* s) {
  const __m512i offset = _mm512_set1_epi8(char(kOffset));
#pragma GCC unroll 4
  for (int t = 0; t < M; t++) s[t] = _mm512_setzero_si512();
  size_t j = 0;
  for (; j + 64 <= stride; j += 64) {
    const __m512i u = _mm512_add_epi8(_mm512_loadu_si512(a + j), offset);
#pragma GCC unroll 4
    for (int t = 0; t < M; t++) s[t] = _mm512_dpbusd_epi32(s[t], u, _mm512_loadu_si512(b[t] + j));
  }
  if (j < stride) {
    const __mmask64 m = Tail64(stride - j);
    const __m512i u = _mm512_add_epi8(_mm512_maskz_loadu_epi8(m, a + j), offset);
#pragma GCC unroll 4
    for (int t = 0; t < M; t++) {
      s[t] = _mm512_dpbusd_epi32(s[t], u, _mm512_maskz_loadu_epi8(m, b[t] + j));
    }
  }
}

}  // namespace
}  // namespace pipnn
}  // namespace tenann

#include "tenann/index/internal/pipnn/int8_rows_avx512.h"

namespace tenann {
namespace pipnn {
namespace {

const Int8Kernels kKernels = {"avx512vnni", 8,           Stride,        EncodeRow,
                              BlockKnn,     PackCenters, AssignCenters, Distances,
                              Prune,        Offer,       OfferBlock,    internal::SketchRowAvx2};

}  // namespace

namespace internal {
const Int8Kernels* Avx512VnniKernels() { return &kKernels; }
}  // namespace internal

}  // namespace pipnn
}  // namespace tenann

#endif  // __x86_64__
