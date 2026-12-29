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

// The PiPNN kernels with AVX-512 for CPUs without VNNI (Skylake). On the codes of the AVX2 kernels,
// and with the same results: vpmaddubsw saturates at 16 bits, so codes are 7 bits (-63..63), one
// side of a dot product is taken as q + 64 (1..127) and four products add up in 16 bits (4 * 127 *
// 63 = 32004) before they are widened. The rest of the kernels is in int8_rows_avx512.h.

#include "tenann/index/internal/pipnn/int8_rows.h"

#if defined(__x86_64__)

#include <immintrin.h>

#include <cstring>

#define PIPNN_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))

namespace tenann {
namespace pipnn {
namespace {

constexpr int kMinCode = -63, kMaxCode = 63, kOffset = 64;

size_t Stride(size_t d) { return (d + 7) / 8 * 8; }  // Tile takes 8 dimensions at once

inline __mmask64 Tail64(size_t bytes) { return bytes >= 64 ? ~0ull : (1ull << bytes) - 1; }

PIPNN_AVX512 inline __m512i AddDot(__m512i s, __m512i u, __m512i q) {
  return _mm512_add_epi32(s, _mm512_madd_epi16(_mm512_maddubs_epi16(u, q), _mm512_set1_epi16(1)));
}

// Two at once: they are widened together.
PIPNN_AVX512 inline __m512i AddTwoDots(__m512i s, __m512i u0, __m512i q0, __m512i u1, __m512i q1) {
  const __m512i pairs =
      _mm512_add_epi16(_mm512_maddubs_epi16(u0, q0), _mm512_maddubs_epi16(u1, q1));
  return _mm512_add_epi32(s, _mm512_madd_epi16(pairs, _mm512_set1_epi16(1)));
}

template <int MR>
PIPNN_AVX512 void Tile(const int8_t* const* a, const uint8_t* panel, size_t G, __m512i (*acc)[3]) {
  __m512i s[MR][3];
#pragma GCC unroll 8
  for (int r = 0; r < MR; r++) s[r][0] = s[r][1] = s[r][2] = _mm512_setzero_si512();
  const int8_t* p[MR];
#pragma GCC unroll 8
  for (int r = 0; r < MR; r++) p[r] = a[r];
  for (size_t g = 0; g < G; g += 2) {
    const uint8_t* b = panel + g * 192;
#pragma GCC unroll 8
    for (int r = 0; r < MR; r++) {
      int32_t w0, w1;
      memcpy(&w0, p[r] + g * 4, 4);
      memcpy(&w1, p[r] + g * 4 + 4, 4);
      const __m512i q0 = _mm512_set1_epi32(w0), q1 = _mm512_set1_epi32(w1);
#pragma GCC unroll 3
      for (int v = 0; v < 3; v++) {
        s[r][v] = AddTwoDots(s[r][v], _mm512_load_si512(b + v * 64), q0,
                             _mm512_load_si512(b + 192 + v * 64), q1);
      }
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
  for (; j + 128 <= stride; j += 128) {
    const __m512i u0 = _mm512_add_epi8(_mm512_loadu_si512(a + j), offset);
    const __m512i u1 = _mm512_add_epi8(_mm512_loadu_si512(a + j + 64), offset);
#pragma GCC unroll 4
    for (int t = 0; t < M; t++) {
      s[t] =
          AddTwoDots(s[t], u0, _mm512_loadu_si512(b[t] + j), u1, _mm512_loadu_si512(b[t] + j + 64));
    }
  }
  for (; j < stride; j += 64) {
    const __mmask64 m = Tail64(stride - j);
    const __m512i u = _mm512_add_epi8(_mm512_maskz_loadu_epi8(m, a + j), offset);
#pragma GCC unroll 4
    for (int t = 0; t < M; t++) s[t] = AddDot(s[t], u, _mm512_maskz_loadu_epi8(m, b[t] + j));
  }
}

}  // namespace
}  // namespace pipnn
}  // namespace tenann

#include "tenann/index/internal/pipnn/int8_rows_avx512.h"

namespace tenann {
namespace pipnn {
namespace {

const Int8Kernels kKernels = {"avx512bw", 7,           Stride,        EncodeRow,
                              BlockKnn,   PackCenters, AssignCenters, Distances,
                              Prune,      Offer,       OfferBlock,    internal::SketchRowAvx2};

}  // namespace

namespace internal {
const Int8Kernels* Avx512BwKernels() { return &kKernels; }
}  // namespace internal

}  // namespace pipnn
}  // namespace tenann

#endif  // __x86_64__
