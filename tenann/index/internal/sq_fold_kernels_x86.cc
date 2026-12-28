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

#include "tenann/index/internal/sq_fold_kernels.h"

#if defined(__x86_64__)

#include <immintrin.h>

#include <cstring>

namespace tenann {
namespace {

__attribute__((target("avx2,fma"))) inline float hsum256(__m256 a) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_movehdup_ps(s));
  return _mm_cvtss_f32(s);
}

// d % 16 == 0
__attribute__((target("avx2,fma"))) float Dot1Avx2(const uint8_t* c, const float* q, size_t d) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  for (size_t i = 0; i < d; i += 16) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i));
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b, 8)));
    a0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(q + i), a0);
    a1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(q + i + 8), a1);
  }
  return hsum256(_mm256_add_ps(a0, a1));
}

__attribute__((target("avx2,fma"))) void Dot4Avx2(const uint8_t* const* c, const float* q, size_t d,
                                                   float* out) {
  __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (size_t i = 0; i < d; i += 8) {
    const __m256 qv = _mm256_loadu_ps(q + i);
    for (int k = 0; k < 4; ++k) {
      const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c[k] + i));
      a[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)), qv, a[k]);
    }
  }
  for (int k = 0; k < 4; ++k) out[k] = hsum256(a[k]);
}

// d % 32 == 0
__attribute__((target("avx512f,avx512bw"))) float Dot1Avx512(const uint8_t* c, const float* q, size_t d) {
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  for (size_t i = 0; i < d; i += 32) {
    const __m512 f0 =
        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i))));
    const __m512 f1 =
        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i + 16))));
    a0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(q + i), a0);
    a1 = _mm512_fmadd_ps(f1, _mm512_loadu_ps(q + i + 16), a1);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}

__attribute__((target("avx512f,avx512bw"))) void Dot4Avx512(const uint8_t* const* c, const float* q, size_t d,
                                                             float* out) {
  __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
  for (size_t i = 0; i < d; i += 16) {
    const __m512 qv = _mm512_loadu_ps(q + i);
    for (int k = 0; k < 4; ++k) {
      const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c[k] + i));
      a[k] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b)), qv, a[k]);
    }
  }
  for (int k = 0; k < 4; ++k) out[k] = _mm512_reduce_add_ps(a[k]);
}

// L2: sum_j (z_j - s_j c_j)^2, one code or four.
__attribute__((target("avx2,fma"))) float L2Fold1Avx2(const uint8_t* c, const float* z, const float* sc, size_t d) {
  __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
  for (size_t i = 0; i < d; i += 16) {
    __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i));
    __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
    __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b, 8)));
    __m256 t0 = _mm256_fnmadd_ps(f0, _mm256_loadu_ps(sc + i), _mm256_loadu_ps(z + i));
    __m256 t1 = _mm256_fnmadd_ps(f1, _mm256_loadu_ps(sc + i + 8), _mm256_loadu_ps(z + i + 8));
    a0 = _mm256_fmadd_ps(t0, t0, a0);
    a1 = _mm256_fmadd_ps(t1, t1, a1);
  }
  return hsum256(_mm256_add_ps(a0, a1));
}

__attribute__((target("avx2,fma"))) void L2Fold4Avx2(const uint8_t* const* c, const float* z, const float* sc, size_t d,
                                                     float* out) {
  __m256 a[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
  for (size_t i = 0; i < d; i += 8) {
    const __m256 zv = _mm256_loadu_ps(z + i), sv = _mm256_loadu_ps(sc + i);
    for (int k = 0; k < 4; ++k) {
      const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(c[k] + i));
      const __m256 t = _mm256_fnmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)), sv, zv);
      a[k] = _mm256_fmadd_ps(t, t, a[k]);
    }
  }
  for (int k = 0; k < 4; ++k) out[k] = hsum256(a[k]);
}

__attribute__((target("avx512f,avx512bw"))) float L2Fold1Avx512(const uint8_t* c, const float* z, const float* sc,
                                                                size_t d) {
  __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
  for (size_t i = 0; i < d; i += 32) {
    const __m512 f0 =
        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i))));
    const __m512 f1 =
        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i + 16))));
    const __m512 t0 = _mm512_fnmadd_ps(f0, _mm512_loadu_ps(sc + i), _mm512_loadu_ps(z + i));
    const __m512 t1 = _mm512_fnmadd_ps(f1, _mm512_loadu_ps(sc + i + 16), _mm512_loadu_ps(z + i + 16));
    a0 = _mm512_fmadd_ps(t0, t0, a0);
    a1 = _mm512_fmadd_ps(t1, t1, a1);
  }
  return _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
}

__attribute__((target("avx512f,avx512bw"))) void L2Fold4Avx512(const uint8_t* const* c, const float* z, const float* sc,
                                                               size_t d, float* out) {
  __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
  for (size_t i = 0; i < d; i += 16) {
    const __m512 zv = _mm512_loadu_ps(z + i), sv = _mm512_loadu_ps(sc + i);
    for (int k = 0; k < 4; ++k) {
      const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(c[k] + i));
      const __m512 t = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b)), sv, zv);
      a[k] = _mm512_fmadd_ps(t, t, a[k]);
    }
  }
  for (int k = 0; k < 4; ++k) out[k] = _mm512_reduce_add_ps(a[k]);
}

// Between two codes, decoded in registers: L2 sum_j (s_j (c_j - c'_j))^2; inner product
// sum_j (o_j + s_j c_j) (o_j + s_j c'_j).
__attribute__((target("avx2,fma"))) float L2SymAvx2(const uint8_t* c1, const uint8_t* c2, const float* sc, size_t d) {
  __m256 a = _mm256_setzero_ps();
  for (size_t i = 0; i < d; i += 8) {
    const __m256i x = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + i)));
    const __m256i y = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + i)));
    const __m256 t = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(x, y)), _mm256_loadu_ps(sc + i));
    a = _mm256_fmadd_ps(t, t, a);
  }
  return hsum256(a);
}

__attribute__((target("avx512f,avx512bw"))) float L2SymAvx512(const uint8_t* c1, const uint8_t* c2, const float* sc,
                                                              size_t d) {
  __m512 a = _mm512_setzero_ps();
  for (size_t i = 0; i < d; i += 16) {
    const __m512i x = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + i)));
    const __m512i y = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + i)));
    const __m512 t = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(x, y)), _mm512_loadu_ps(sc + i));
    a = _mm512_fmadd_ps(t, t, a);
  }
  return _mm512_reduce_add_ps(a);
}

__attribute__((target("avx2,fma"))) float IPSymAvx2(const uint8_t* c1, const uint8_t* c2, const float* sc,
                                                    const float* off, size_t d) {
  __m256 a = _mm256_setzero_ps();
  for (size_t i = 0; i < d; i += 8) {
    const __m256 sv = _mm256_loadu_ps(sc + i), ov = _mm256_loadu_ps(off + i);
    const __m256 x = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + i)))), sv, ov);
    const __m256 y = _mm256_fmadd_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + i)))), sv, ov);
    a = _mm256_fmadd_ps(x, y, a);
  }
  return hsum256(a);
}

__attribute__((target("avx512f,avx512bw"))) float IPSymAvx512(const uint8_t* c1, const uint8_t* c2, const float* sc,
                                                              const float* off, size_t d) {
  __m512 a = _mm512_setzero_ps();
  for (size_t i = 0; i < d; i += 16) {
    const __m512 sv = _mm512_loadu_ps(sc + i), ov = _mm512_loadu_ps(off + i);
    const __m512 x = _mm512_fmadd_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c1 + i)))), sv, ov);
    const __m512 y = _mm512_fmadd_ps(
        _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c2 + i)))), sv, ov);
    a = _mm512_fmadd_ps(x, y, a);
  }
  return _mm512_reduce_add_ps(a);
}

// sum_j a_j c_j with a_j int16: the query folded and scaled to int16, codes widened to int16, multiplied in pairs
// into int32 lanes (madd). A lane holds at most d/16 pair sums of 2 * 255 * |a| (AVX2; AVX-512 half as many),
// which the scale of a keeps below 2^31; the lanes are summed as floats.
__attribute__((target("avx2,fma"))) float DotI16Avx2(const uint8_t* c, const int16_t* a, size_t d) {
  __m256i acc = _mm256_setzero_si256();
  for (size_t i = 0; i < d; i += 16) {
    const __m256i cw = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + i)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(cw, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i))));
  }
  return hsum256(_mm256_cvtepi32_ps(acc));
}

__attribute__((target("avx2,fma"))) void DotI16x4Avx2(const uint8_t* const* c, const int16_t* a, size_t d, float* out) {
  __m256i acc[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
  for (size_t i = 0; i < d; i += 16) {
    const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
    for (int k = 0; k < 4; ++k) {
      const __m256i cw = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c[k] + i)));
      acc[k] = _mm256_add_epi32(acc[k], _mm256_madd_epi16(cw, av));
    }
  }
  for (int k = 0; k < 4; ++k) out[k] = hsum256(_mm256_cvtepi32_ps(acc[k]));
}

__attribute__((target("avx512f,avx512bw"))) float DotI16Avx512(const uint8_t* c, const int16_t* a, size_t d) {
  __m512i acc = _mm512_setzero_si512();
  for (size_t i = 0; i < d; i += 32) {
    const __m512i cw = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + i)));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(cw, _mm512_loadu_si512(a + i)));
  }
  return _mm512_reduce_add_ps(_mm512_cvtepi32_ps(acc));
}

__attribute__((target("avx512f,avx512bw"))) void DotI16x4Avx512(const uint8_t* const* c, const int16_t* a, size_t d,
                                                                float* out) {
  __m512i acc[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
  for (size_t i = 0; i < d; i += 32) {
    const __m512i av = _mm512_loadu_si512(a + i);
    for (int k = 0; k < 4; ++k) {
      const __m512i cw = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[k] + i)));
      acc[k] = _mm512_add_epi32(acc[k], _mm512_madd_epi16(cw, av));
    }
  }
  for (int k = 0; k < 4; ++k) out[k] = _mm512_reduce_add_ps(_mm512_cvtepi32_ps(acc[k]));
}

// SQ4: byte k holds dimension 2k in its low nibble and 2k + 1 in its high nibble (faiss' Codec4bit), and code c
// decodes to o_j + s_j c with s_j = vdiff_j / 15. The query is kept split into its even and odd dimensions, so each
// nibble meets its multiplier where it lies, with no interleaving. A lane holds at most d/32 sums of 4 * 15 * |a|
// (AVX2; AVX-512 half as many), which the scale of a keeps below 2^31.
__attribute__((target("avx2,fma"))) float Dot4bitAvx2(const uint8_t* c, const int16_t* ae, const int16_t* ao,
                                                      size_t half) {
  const __m256i m = _mm256_set1_epi16(0x0F);
  __m256i acc = _mm256_setzero_si256();
  for (size_t k = 0; k < half; k += 16) {
    const __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c + k)));
    acc = _mm256_add_epi32(
        acc, _mm256_madd_epi16(_mm256_and_si256(b, m), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ae + k))));
    acc = _mm256_add_epi32(
        acc, _mm256_madd_epi16(_mm256_srli_epi16(b, 4), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ao + k))));
  }
  return hsum256(_mm256_cvtepi32_ps(acc));
}

__attribute__((target("avx2,fma"))) void Dot4bitx4Avx2(const uint8_t* const* c, const int16_t* ae, const int16_t* ao,
                                                       size_t half, float* out) {
  const __m256i m = _mm256_set1_epi16(0x0F);
  __m256i acc[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
  for (size_t k = 0; k < half; k += 16) {
    const __m256i ev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ae + k));
    const __m256i ov = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ao + k));
    for (int i = 0; i < 4; ++i) {
      const __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(c[i] + k)));
      acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(_mm256_and_si256(b, m), ev));
      acc[i] = _mm256_add_epi32(acc[i], _mm256_madd_epi16(_mm256_srli_epi16(b, 4), ov));
    }
  }
  for (int i = 0; i < 4; ++i) out[i] = hsum256(_mm256_cvtepi32_ps(acc[i]));
}

__attribute__((target("avx512f,avx512bw"))) float Dot4bitAvx512(const uint8_t* c, const int16_t* ae, const int16_t* ao,
                                                                size_t half) {
  const __m512i m = _mm512_set1_epi16(0x0F);
  __m512i acc = _mm512_setzero_si512();
  for (size_t k = 0; k < half; k += 32) {
    const __m512i b = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c + k)));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_and_si512(b, m), _mm512_loadu_si512(ae + k)));
    acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_srli_epi16(b, 4), _mm512_loadu_si512(ao + k)));
  }
  return _mm512_reduce_add_ps(_mm512_cvtepi32_ps(acc));
}

__attribute__((target("avx512f,avx512bw"))) void Dot4bitx4Avx512(const uint8_t* const* c, const int16_t* ae,
                                                                 const int16_t* ao, size_t half, float* out) {
  const __m512i m = _mm512_set1_epi16(0x0F);
  __m512i acc[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512()};
  for (size_t k = 0; k < half; k += 32) {
    const __m512i ev = _mm512_loadu_si512(ae + k), ov = _mm512_loadu_si512(ao + k);
    for (int i = 0; i < 4; ++i) {
      const __m512i b = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(c[i] + k)));
      acc[i] = _mm512_add_epi32(acc[i], _mm512_madd_epi16(_mm512_and_si512(b, m), ev));
      acc[i] = _mm512_add_epi32(acc[i], _mm512_madd_epi16(_mm512_srli_epi16(b, 4), ov));
    }
  }
  for (int i = 0; i < 4; ++i) out[i] = _mm512_reduce_add_ps(_mm512_cvtepi32_ps(acc[i]));
}

// sum_j s_j^2 c_j^2 of one SQ4 code, s split into even and odd dimensions as the query is.
__attribute__((target("avx2,fma"))) float Norm4bitAvx2(const uint8_t* c, const float* se, const float* so,
                                                       size_t half) {
  const __m256i m = _mm256_set1_epi32(0x0F);
  __m256 a = _mm256_setzero_ps();
  for (size_t k = 0; k < half; k += 8) {
    const __m256i b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + k)));
    const __m256 te = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b, m)), _mm256_loadu_ps(se + k));
    const __m256 to = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b, 4)), _mm256_loadu_ps(so + k));
    a = _mm256_fmadd_ps(te, te, a);
    a = _mm256_fmadd_ps(to, to, a);
  }
  return hsum256(a);
}

// Between two SQ4 codes, decoded in registers: L2 sum_j (s_j (c_j - c'_j))^2, inner product
// sum_j (o_j + s_j c_j) (o_j + s_j c'_j); s and o split into even and odd dimensions as the query is.
__attribute__((target("avx2,fma"))) float Sym4bitAvx2(const uint8_t* c1, const uint8_t* c2, const float* se,
                                                      const float* so, const float* oe, const float* oo, size_t half,
                                                      bool l2) {
  const __m256i m = _mm256_set1_epi32(0x0F);
  __m256 a = _mm256_setzero_ps();
  for (size_t k = 0; k < half; k += 8) {
    const __m256i b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c1 + k)));
    const __m256i b2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c2 + k)));
    const __m256 l1 = _mm256_cvtepi32_ps(_mm256_and_si256(b1, m)), h1 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b1, 4));
    const __m256 l2v = _mm256_cvtepi32_ps(_mm256_and_si256(b2, m)), h2 = _mm256_cvtepi32_ps(_mm256_srli_epi32(b2, 4));
    const __m256 sev = _mm256_loadu_ps(se + k), sov = _mm256_loadu_ps(so + k);
    if (l2) {
      const __m256 te = _mm256_mul_ps(_mm256_sub_ps(l1, l2v), sev), to = _mm256_mul_ps(_mm256_sub_ps(h1, h2), sov);
      a = _mm256_fmadd_ps(te, te, a);
      a = _mm256_fmadd_ps(to, to, a);
    } else {
      const __m256 oev = _mm256_loadu_ps(oe + k), oov = _mm256_loadu_ps(oo + k);
      a = _mm256_fmadd_ps(_mm256_fmadd_ps(l1, sev, oev), _mm256_fmadd_ps(l2v, sev, oev), a);
      a = _mm256_fmadd_ps(_mm256_fmadd_ps(h1, sov, oov), _mm256_fmadd_ps(h2, sov, oov), a);
    }
  }
  return hsum256(a);
}

constexpr FoldKernels kAvx2 = {"AVX2",     Dot1Avx2,  Dot4Avx2,   L2Fold1Avx2,  L2Fold4Avx2,   L2SymAvx2,   IPSymAvx2,
                               DotI16Avx2, DotI16x4Avx2, Dot4bitAvx2, Dot4bitx4Avx2, Norm4bitAvx2, Sym4bitAvx2};
constexpr FoldKernels kAvx512 = {"AVX-512",   Dot1Avx512,   Dot4Avx512,     L2Fold1Avx512, L2Fold4Avx512,
                                 L2SymAvx512, IPSymAvx512,  DotI16Avx512,   DotI16x4Avx512, Dot4bitAvx512,
                                 Dot4bitx4Avx512, Norm4bitAvx2, Sym4bitAvx2};

bool HasAvx2() {
  static const bool has = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return has;
}

bool HasAvx512() {
  static const bool has =
      HasAvx2() && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
  return has;
}

}  // namespace

const FoldKernels* PickFoldKernels(int bits, size_t d) {
  // The AVX-512 kernels read 32 bytes of a code at a time.
  if (HasAvx512() && d * bits / 8 % 32 == 0) return &kAvx512;
  return HasAvx2() ? &kAvx2 : nullptr;
}

const FoldKernels* FoldKernelsOf(const char* level) {
  if (strcmp(level, "avx512") == 0) return HasAvx512() ? &kAvx512 : nullptr;
  if (strcmp(level, "avx2") == 0) return HasAvx2() ? &kAvx2 : nullptr;
  return nullptr;
}

}  // namespace tenann

#endif  // __x86_64__
