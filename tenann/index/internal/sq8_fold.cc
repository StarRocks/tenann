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

#include "tenann/index/internal/sq8_fold.h"

#if defined(__x86_64__)

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <typeinfo>
#include <utility>
#include <vector>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/impl/DistanceComputer.h"
#include "tenann/common/logging.h"

namespace tenann {
namespace {

using faiss::idx_t;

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

// sum_j s_j^2 c_j^2 of one code: the per-code term of the L2 expansion.
__attribute__((target("avx2,fma"))) float CodeNormAvx2(const uint8_t* c, const float* sc, size_t d) {
  __m256 a = _mm256_setzero_ps();
  for (size_t i = 0; i < d; i += 8) {
    const __m256 t = _mm256_mul_ps(
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(c + i)))),
        _mm256_loadu_ps(sc + i));
    a = _mm256_fmadd_ps(t, t, a);
  }
  return hsum256(a);
}

// L2 norms of stored codes. A build computes them as it adds rows; a read index starts with every norm unset (NaN)
// and a search computes one the first time it reaches its row, so loading pays nothing. Concurrent searches may
// compute the same norm: the same value, stored relaxed.
inline float LoadNorm(const float* p) {
  float v;
  __atomic_load(p, &v, __ATOMIC_RELAXED);
  return v;
}

inline void StoreNorm(float* p, float v) { __atomic_store(p, &v, __ATOMIC_RELAXED); }

// Dimension weights s_j^2 alike enough for one int16 scale: the widest no more than 16x the median. Where one range
// is far wider than the median (an outlier dimension), the narrow ones would round to a few steps.
bool WeightsAlike(const std::vector<float>& s) {
  if (s.empty()) return false;
  std::vector<float> w(s.size());
  for (size_t j = 0; j < s.size(); ++j) w[j] = s[j] * s[j];
  const float wmax = *std::max_element(w.begin(), w.end());
  std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end());
  const float wmed = w[w.size() / 2];
  return wmed > 0 && wmax <= 16.0f * wmed;
}

// Ranges far beyond any embedding (1e30 rows) would overflow the folded sums of squares; faiss keeps those.
bool RangesFinite(const faiss::IndexScalarQuantizer& sq) {
  for (float v : sq.sq.trained) {
    if (!std::isfinite(v) || std::fabs(v) > 1e12f) return false;
  }
  return true;
}

struct FoldedSq8Computer final : faiss::FlatCodesDistanceComputer {
  const faiss::IndexScalarQuantizer& ix;
  const size_t d;
  const float* sc;   // s_j = vdiff_j / 255
  const float* off;  // o_j = vmin_j + 0.5 s_j: code c decodes to o_j + s_j c
  float* norms;      // L2: sum_j s_j^2 c_j^2 of every stored code, NaN until first computed
  const bool wide;
  const bool l2;
  const bool use_float;
  std::vector<float> qf;    // float kernels: inner product q_j s_j, L2 z_j = q_j - o_j; int kernels: q_j s_j or z_j s_j
  std::vector<int16_t> qa;  // int kernels: qf over alpha
  std::vector<float> qz;    // L2: z_j
  float alpha = 1;
  float bias = 0;  // inner product: sum_j q_j o_j; L2 (int kernels): sum_j z_j^2

  FoldedSq8Computer(const faiss::IndexScalarQuantizer& ix, const float* sc, const float* off, float* norms, bool wide,
                    bool int_ok)
      : faiss::FlatCodesDistanceComputer(ix.codes.data(), ix.code_size),
        ix(ix),
        d(ix.d),
        sc(sc),
        off(off),
        norms(norms),
        wide(wide),
        l2(ix.metric_type == faiss::METRIC_L2),
        use_float(!int_ok || (ix.metric_type == faiss::METRIC_L2 && norms == nullptr)),
        qf(ix.d),
        qa(ix.d),
        qz(ix.d) {}

  void set_query(const float* x) override {
    double b = 0;
    for (size_t j = 0; j < d; ++j) {
      if (l2) {
        const float z = x[j] - off[j];
        qz[j] = z;
        qf[j] = use_float ? z : z * sc[j];
        b += static_cast<double>(z) * z;
      } else {
        qf[j] = x[j] * sc[j];
        b += static_cast<double>(x[j]) * off[j];
      }
    }
    bias = static_cast<float>(b);
    if (use_float) return;
    // Scale to int16 so that no int32 lane can overflow: a lane sums d/16 pairs of 255 * |a| at most.
    const double lane_pairs = static_cast<double>((d + 15) / 16);
    const double amax = std::min(32767.0, std::floor(2147483647.0 / (2.0 * 255.0 * lane_pairs)));
    float m = 0;
    for (size_t j = 0; j < d; ++j) m = std::max(m, std::fabs(qf[j]));
    alpha = m > 0 ? static_cast<float>(m / amax) : 1.0f;
    for (size_t j = 0; j < d; ++j) qa[j] = static_cast<int16_t>(std::lrint(qf[j] / alpha));
  }

  float Finish(float dot, idx_t i) const {
    if (l2) {
      float n = LoadNorm(norms + i);
      if (std::isnan(n)) {
        n = CodeNormAvx2(codes + i * code_size, sc, d);
        StoreNorm(norms + i, n);
      }
      return bias - 2.0f * alpha * dot + n;
    }
    return bias + alpha * dot;
  }

  float distance_to_code(const uint8_t* code) override {
    if (use_float) {
      if (l2) return wide ? L2Fold1Avx512(code, qf.data(), sc, d) : L2Fold1Avx2(code, qf.data(), sc, d);
      return bias + (wide ? Dot1Avx512(code, qf.data(), d) : Dot1Avx2(code, qf.data(), d));
    }
    // L2 needs the norm of a stored code; a code from elsewhere takes the float loop.
    const idx_t i = (code - codes) / code_size;
    if (l2 && (code < codes || i >= ix.ntotal)) {
      float o = 0;
      for (size_t j = 0; j < d; ++j) {
        const float t = qz[j] - sc[j] * code[j];
        o += t * t;
      }
      return o;
    }
    return Finish(wide ? DotI16Avx512(code, qa.data(), d) : DotI16Avx2(code, qa.data(), d), i);
  }

  void distances_batch_4(const idx_t i0, const idx_t i1, const idx_t i2, const idx_t i3, float& d0, float& d1,
                         float& d2, float& d3) override {
    const uint8_t* c[4] = {codes + i0 * code_size, codes + i1 * code_size, codes + i2 * code_size,
                           codes + i3 * code_size};
    float o[4];
    if (use_float) {
      if (l2) {
        if (wide) {
          L2Fold4Avx512(c, qf.data(), sc, d, o);
        } else {
          L2Fold4Avx2(c, qf.data(), sc, d, o);
        }
        d0 = o[0], d1 = o[1], d2 = o[2], d3 = o[3];
        return;
      }
      if (wide) {
        Dot4Avx512(c, qf.data(), d, o);
      } else {
        Dot4Avx2(c, qf.data(), d, o);
      }
      d0 = bias + o[0], d1 = bias + o[1], d2 = bias + o[2], d3 = bias + o[3];
      return;
    }
    if (wide) {
      DotI16x4Avx512(c, qa.data(), d, o);
    } else {
      DotI16x4Avx2(c, qa.data(), d, o);
    }
    d0 = Finish(o[0], i0), d1 = Finish(o[1], i1), d2 = Finish(o[2], i2), d3 = Finish(o[3], i3);
  }

  // Between two stored vectors, which graph construction asks for: decoded in registers.
  float symmetric_dis(idx_t i, idx_t j) override {
    const uint8_t* a = codes + i * code_size;
    const uint8_t* b = codes + j * code_size;
    if (l2) return wide ? L2SymAvx512(a, b, sc, d) : L2SymAvx2(a, b, sc, d);
    return wide ? IPSymAvx512(a, b, sc, off, d) : IPSymAvx2(a, b, sc, off, d);
  }
};

struct FoldedSq8Storage final : faiss::IndexScalarQuantizer {
  bool wide = false;
  bool int_ok = false;               // dimension weights alike: the int16 kernels; otherwise the float ones
  std::vector<float> scale;          // vdiff_j / 255
  std::vector<float> offset;         // vmin_j + 0.5 vdiff_j / 255
  mutable std::vector<float> norms;  // L2: sum_j scale_j^2 c_j^2 per stored code; not written
  FoldedSq8Storage(const faiss::IndexScalarQuantizer& o, bool wide)
      : faiss::IndexScalarQuantizer(o), wide(wide), scale(o.d), offset(o.d) {
    for (size_t j = 0; j < scale.size(); ++j) {
      scale[j] = sq.trained[d + j] / 255.0f;
      offset[j] = sq.trained[j] + 0.5f * scale[j];
    }
    int_ok = WeightsAlike(scale);
  }
  // Rows added to the storage: their norms, in parallel.
  void UpdateNorms() {
    if (metric_type != faiss::METRIC_L2) return;
    const idx_t n0 = static_cast<idx_t>(norms.size());
    norms.resize(ntotal);
#pragma omp parallel for if (ntotal - n0 > 4096)
    for (idx_t i = n0; i < ntotal; ++i) norms[i] = CodeNormAvx2(codes.data() + i * code_size, scale.data(), d);
  }
  // A read index: every norm unset until a search reaches its row.
  void LazyNorms() {
    if (metric_type == faiss::METRIC_L2) norms.assign(ntotal, std::numeric_limits<float>::quiet_NaN());
  }
  void add(idx_t n, const float* x) override {
    faiss::IndexScalarQuantizer::add(n, x);
    UpdateNorms();
  }
  void add_sa_codes(idx_t n, const uint8_t* x, const idx_t* xids) override {
    faiss::IndexScalarQuantizer::add_sa_codes(n, x, xids);
    UpdateNorms();
  }
  void reset() override {
    faiss::IndexScalarQuantizer::reset();
    norms.clear();
  }
  faiss::FlatCodesDistanceComputer* get_FlatCodesDistanceComputer() const override {
    const bool norms_ready = static_cast<idx_t>(norms.size()) == ntotal;
    return new FoldedSq8Computer(*this, scale.data(), offset.data(),
                                 metric_type == faiss::METRIC_L2 && norms_ready ? norms.data() : nullptr, wide, int_ok);
  }
};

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

struct FoldedSq4Computer final : faiss::FlatCodesDistanceComputer {
  const faiss::IndexScalarQuantizer& ix;
  const size_t d, half;
  const float *se, *so, *oe, *oo;  // s_j = vdiff_j / 15, o_j = vmin_j + 0.5 s_j, even and odd dimensions
  float* norms;                    // L2: sum_j s_j^2 c_j^2 of every stored code, NaN until first computed
  const bool wide, l2;
  std::vector<int16_t> ae, ao;  // q_j s_j (inner product) or z_j s_j (L2, z_j = q_j - o_j), over alpha
  std::vector<float> zq;        // the query, for codes from elsewhere
  float alpha = 1, bias = 0;    // inner product: sum_j q_j o_j; L2: sum_j z_j^2

  FoldedSq4Computer(const faiss::IndexScalarQuantizer& ix, const float* se, const float* so, const float* oe,
                    const float* oo, float* norms, bool wide)
      : faiss::FlatCodesDistanceComputer(ix.codes.data(), ix.code_size),
        ix(ix),
        d(ix.d),
        half(ix.d / 2),
        se(se),
        so(so),
        oe(oe),
        oo(oo),
        norms(norms),
        wide(wide),
        l2(ix.metric_type == faiss::METRIC_L2),
        ae(ix.d / 2),
        ao(ix.d / 2),
        zq(ix.d) {}

  void set_query(const float* x) override {
    std::vector<float> a(d);
    double b = 0;
    float m = 0;
    for (size_t j = 0; j < d; ++j) {
      const float s = (j & 1) ? so[j / 2] : se[j / 2], o = (j & 1) ? oo[j / 2] : oe[j / 2];
      zq[j] = x[j];
      if (l2) {
        const float z = x[j] - o;
        a[j] = z * s;
        b += static_cast<double>(z) * z;
      } else {
        a[j] = x[j] * s;
        b += static_cast<double>(x[j]) * o;
      }
      m = std::max(m, std::fabs(a[j]));
    }
    bias = static_cast<float>(b);
    const double amax = std::min(32767.0, std::floor(2147483647.0 / (4.0 * 15.0 * static_cast<double>((d + 31) / 32))));
    alpha = m > 0 ? static_cast<float>(m / amax) : 1.0f;
    for (size_t k = 0; k < half; ++k) {
      ae[k] = static_cast<int16_t>(std::lrint(a[2 * k] / alpha));
      ao[k] = static_cast<int16_t>(std::lrint(a[2 * k + 1] / alpha));
    }
  }

  float Finish(float dot, idx_t i) const {
    if (l2) {
      float n = LoadNorm(norms + i);
      if (std::isnan(n)) {
        n = Norm4bitAvx2(codes + i * code_size, se, so, half);
        StoreNorm(norms + i, n);
      }
      return bias - 2.0f * alpha * dot + n;
    }
    return bias + alpha * dot;
  }

  float distance_to_code(const uint8_t* code) override {
    const idx_t i = (code - codes) / code_size;
    if (code < codes || i >= ix.ntotal) {  // a code from elsewhere: decode it
      double r = 0;
      for (size_t j = 0; j < d; ++j) {
        const int c = (code[j / 2] >> ((j & 1) << 2)) & 0x0F;
        const float s = (j & 1) ? so[j / 2] : se[j / 2], o = (j & 1) ? oo[j / 2] : oe[j / 2];
        const float v = o + s * c;
        r += l2 ? static_cast<double>(zq[j] - v) * (zq[j] - v) : static_cast<double>(zq[j]) * v;
      }
      return static_cast<float>(r);
    }
    return Finish(
        wide ? Dot4bitAvx512(code, ae.data(), ao.data(), half) : Dot4bitAvx2(code, ae.data(), ao.data(), half), i);
  }

  void distances_batch_4(const idx_t i0, const idx_t i1, const idx_t i2, const idx_t i3, float& d0, float& d1,
                         float& d2, float& d3) override {
    const uint8_t* c[4] = {codes + i0 * code_size, codes + i1 * code_size, codes + i2 * code_size,
                           codes + i3 * code_size};
    float o[4];
    if (wide) {
      Dot4bitx4Avx512(c, ae.data(), ao.data(), half, o);
    } else {
      Dot4bitx4Avx2(c, ae.data(), ao.data(), half, o);
    }
    d0 = Finish(o[0], i0), d1 = Finish(o[1], i1), d2 = Finish(o[2], i2), d3 = Finish(o[3], i3);
  }

  float symmetric_dis(idx_t i, idx_t j) override {
    return Sym4bitAvx2(codes + i * code_size, codes + j * code_size, se, so, oe, oo, half, l2);
  }
};

struct FoldedSq4Storage final : faiss::IndexScalarQuantizer {
  bool wide = false;
  std::vector<float> se, so, oe, oo;
  mutable std::vector<float> norms;
  FoldedSq4Storage(const faiss::IndexScalarQuantizer& o, bool wide)
      : faiss::IndexScalarQuantizer(o), wide(wide), se(o.d / 2), so(o.d / 2), oe(o.d / 2), oo(o.d / 2) {
    for (size_t j = 0; j < static_cast<size_t>(d); ++j) {
      const float s = sq.trained[d + j] / 15.0f, off = sq.trained[j] + 0.5f * s;
      ((j & 1) ? so : se)[j / 2] = s;
      ((j & 1) ? oo : oe)[j / 2] = off;
    }
  }
  void UpdateNorms() {
    if (metric_type != faiss::METRIC_L2) return;
    const idx_t n0 = static_cast<idx_t>(norms.size());
    norms.resize(ntotal);
#pragma omp parallel for if (ntotal - n0 > 4096)
    for (idx_t i = n0; i < ntotal; ++i)
      norms[i] = Norm4bitAvx2(codes.data() + i * code_size, se.data(), so.data(), d / 2);
  }
  void LazyNorms() {
    if (metric_type == faiss::METRIC_L2) norms.assign(ntotal, std::numeric_limits<float>::quiet_NaN());
  }
  void add(idx_t n, const float* x) override {
    faiss::IndexScalarQuantizer::add(n, x);
    UpdateNorms();
  }
  void add_sa_codes(idx_t n, const uint8_t* x, const idx_t* xids) override {
    faiss::IndexScalarQuantizer::add_sa_codes(n, x, xids);
    UpdateNorms();
  }
  void reset() override {
    faiss::IndexScalarQuantizer::reset();
    norms.clear();
  }
  faiss::FlatCodesDistanceComputer* get_FlatCodesDistanceComputer() const override {
    // L2 before its norms exist: faiss' own computer.
    if (metric_type == faiss::METRIC_L2 && static_cast<idx_t>(norms.size()) != ntotal) {
      return faiss::IndexScalarQuantizer::get_FlatCodesDistanceComputer();
    }
    return new FoldedSq4Computer(*this, se.data(), so.data(), oe.data(), oo.data(),
                                 metric_type == faiss::METRIC_L2 ? norms.data() : nullptr, wide);
  }
};

// SQ4 runs only the int16 kernels, so it folds only where the dimension weights are alike.
faiss::IndexScalarQuantizer* MakeFoldedSq4(faiss::IndexScalarQuantizer* sq, bool has_avx512) {
  if ((sq->metric_type != faiss::METRIC_INNER_PRODUCT && sq->metric_type != faiss::METRIC_L2) || !sq->is_trained ||
      sq->d % 32 != 0 || sq->sq.trained.size() != 2 * sq->d || !RangesFinite(*sq)) {
    return nullptr;
  }
  std::vector<float> s(sq->d);
  for (size_t j = 0; j < s.size(); ++j) s[j] = sq->sq.trained[sq->d + j] / 15.0f;
  if (!WeightsAlike(s)) return nullptr;
  // Moved, not copied: the copy below sees empty codes, then takes them.
  decltype(sq->codes) codes;
  std::swap(codes, sq->codes);
  auto* folded = new FoldedSq4Storage(*sq, has_avx512 && sq->d % 64 == 0);
  std::swap(folded->codes, codes);
  folded->LazyNorms();
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    T_LOG(INFO) << "tenann: HNSW over SQ4 codes compared with the query folded into the code ranges ("
                << (folded->wide ? "AVX-512" : "AVX2") << ")";
  }
  return folded;
}

faiss::IndexHNSW* UnwrapHnsw(faiss::Index* index) {
  for (;;) {
    if (auto* m = dynamic_cast<faiss::IndexIDMap*>(index)) {
      index = m->index;
    } else if (auto* t = dynamic_cast<faiss::IndexPreTransform*>(index)) {
      index = t->index;
    } else {
      return dynamic_cast<faiss::IndexHNSW*>(index);
    }
  }
}

}  // namespace

size_t FoldedSqExtraBytes(const faiss::Index* storage) {
  if (const auto* s8 = dynamic_cast<const FoldedSq8Storage*>(storage)) {
    return (s8->scale.capacity() + s8->offset.capacity() + s8->norms.capacity()) * sizeof(float);
  }
  if (const auto* s4 = dynamic_cast<const FoldedSq4Storage*>(storage)) {
    return (s4->se.capacity() + s4->so.capacity() + s4->oe.capacity() + s4->oo.capacity() + s4->norms.capacity()) *
           sizeof(float);
  }
  return 0;
}

faiss::IndexScalarQuantizer* MakeFoldedSq(faiss::IndexScalarQuantizer* sq) {
  static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  static const bool has_avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
  if (sq == nullptr || !has_avx2) return nullptr;
  // Exactly faiss' own class: a storage already folded, or any other subclass, is left alone.
  if (typeid(*sq) != typeid(faiss::IndexScalarQuantizer)) return nullptr;
  if (sq->sq.qtype == faiss::ScalarQuantizer::QT_4bit) return MakeFoldedSq4(sq, has_avx512);
  if (sq->sq.qtype != faiss::ScalarQuantizer::QT_8bit ||
      (sq->metric_type != faiss::METRIC_INNER_PRODUCT && sq->metric_type != faiss::METRIC_L2) || !sq->is_trained ||
      sq->d % 16 != 0 || sq->sq.trained.size() != 2 * sq->d || !RangesFinite(*sq)) {
    return nullptr;
  }
  // Moved, not copied: the copy below sees empty codes, then takes them.
  decltype(sq->codes) codes;
  std::swap(codes, sq->codes);
  auto* folded = new FoldedSq8Storage(*sq, has_avx512 && sq->d % 32 == 0);
  std::swap(folded->codes, codes);
  folded->LazyNorms();
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    T_LOG(INFO) << "tenann: HNSW over SQ8 codes compared with the query folded into the code ranges ("
                << (folded->wide ? "AVX-512" : "AVX2") << ")";
  }
  return folded;
}

void FoldSq8Storage(faiss::Index* index) {
  if (index == nullptr) return;
  faiss::IndexHNSW* hnsw = UnwrapHnsw(index);
  if (hnsw == nullptr || !hnsw->own_fields || hnsw->storage == nullptr) return;
  auto* sq = dynamic_cast<faiss::IndexScalarQuantizer*>(hnsw->storage);
  if (faiss::IndexScalarQuantizer* folded = MakeFoldedSq(sq)) {
    hnsw->storage = folded;
    delete sq;
  }
}

}  // namespace tenann

#else  // !__x86_64__

namespace tenann {

// The kernels are x86 only: elsewhere faiss' own distance computer serves.
void FoldSq8Storage(faiss::Index*) {}

faiss::IndexScalarQuantizer* MakeFoldedSq(faiss::IndexScalarQuantizer*) { return nullptr; }

size_t FoldedSqExtraBytes(const faiss::Index*) { return 0; }

}  // namespace tenann

#endif
