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

#include <atomic>
#include <memory>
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

struct FoldedSq8Computer final : faiss::FlatCodesDistanceComputer {
  const faiss::IndexScalarQuantizer& ix;
  const size_t d;
  const float* sc;   // s_j = vdiff_j / 255
  const float* off;  // o_j = vmin_j + 0.5 s_j: code c decodes to o_j + s_j c
  const bool wide;
  const bool l2;
  std::vector<float> qf;  // inner product: q_j s_j; L2: z_j = q_j - o_j
  float bias = 0;         // inner product: sum_j q_j o_j
  // faiss' own computer, for the code-to-code distances graph construction asks for; made on first use, so a
  // search, which never asks for them, does not pay for it.
  std::unique_ptr<faiss::FlatCodesDistanceComputer> stock;

  FoldedSq8Computer(const faiss::IndexScalarQuantizer& ix, const float* sc, const float* off, bool wide)
      : faiss::FlatCodesDistanceComputer(ix.codes.data(), ix.code_size),
        ix(ix),
        d(ix.d),
        sc(sc),
        off(off),
        wide(wide),
        l2(ix.metric_type == faiss::METRIC_L2),
        qf(ix.d) {}

  void set_query(const float* x) override {
    double b = 0;
    for (size_t j = 0; j < d; ++j) {
      if (l2) {
        qf[j] = x[j] - off[j];
      } else {
        qf[j] = x[j] * sc[j];
        b += static_cast<double>(x[j]) * off[j];
      }
    }
    bias = static_cast<float>(b);
  }

  float distance_to_code(const uint8_t* code) override {
    if (l2) return wide ? L2Fold1Avx512(code, qf.data(), sc, d) : L2Fold1Avx2(code, qf.data(), sc, d);
    return bias + (wide ? Dot1Avx512(code, qf.data(), d) : Dot1Avx2(code, qf.data(), d));
  }

  void distances_batch_4(const idx_t i0, const idx_t i1, const idx_t i2, const idx_t i3, float& d0, float& d1,
                         float& d2, float& d3) override {
    const uint8_t* c[4] = {codes + i0 * code_size, codes + i1 * code_size, codes + i2 * code_size,
                           codes + i3 * code_size};
    float o[4];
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
  }

  // Between two stored vectors: graph construction asks for these when rows are added to a folded index (a
  // builder adding after its Flush). faiss' own computer answers them, through its SIMD decode and with its values;
  // the qualified call skips the override, which would build another folded computer.
  float symmetric_dis(idx_t i, idx_t j) override {
    if (stock == nullptr) {
      stock.reset(ix.faiss::IndexScalarQuantizer::get_FlatCodesDistanceComputer());
    }
    return stock->symmetric_dis(i, j);
  }
};

struct FoldedSq8Storage final : faiss::IndexScalarQuantizer {
  bool wide = false;
  std::vector<float> scale;   // vdiff_j / 255
  std::vector<float> offset;  // vmin_j + 0.5 vdiff_j / 255
  FoldedSq8Storage(const faiss::IndexScalarQuantizer& o, bool wide)
      : faiss::IndexScalarQuantizer(o), wide(wide), scale(o.d), offset(o.d) {
    for (size_t j = 0; j < scale.size(); ++j) {
      scale[j] = sq.trained[d + j] / 255.0f;
      offset[j] = sq.trained[j] + 0.5f * scale[j];
    }
  }
  faiss::FlatCodesDistanceComputer* get_FlatCodesDistanceComputer() const override {
    return new FoldedSq8Computer(*this, scale.data(), offset.data(), wide);
  }
};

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

void FoldSq8Storage(faiss::Index* index) {
  static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  static const bool has_avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw");
  if (index == nullptr || !has_avx2) return;
  faiss::IndexHNSW* hnsw = UnwrapHnsw(index);
  if (hnsw == nullptr || !hnsw->own_fields || hnsw->storage == nullptr) return;
  // Exactly faiss' own class: a storage already folded, or any other subclass, is left alone.
  if (typeid(*hnsw->storage) != typeid(faiss::IndexScalarQuantizer)) return;
  auto* sq = static_cast<faiss::IndexScalarQuantizer*>(hnsw->storage);
  if (sq->sq.qtype != faiss::ScalarQuantizer::QT_8bit ||
      (sq->metric_type != faiss::METRIC_INNER_PRODUCT && sq->metric_type != faiss::METRIC_L2) || !sq->is_trained ||
      sq->d % 16 != 0 || sq->sq.trained.size() != 2 * sq->d) {
    return;
  }
  // Moved, not copied: the copy below sees empty codes, then takes them.
  decltype(sq->codes) codes;
  std::swap(codes, sq->codes);
  auto* folded = new FoldedSq8Storage(*sq, has_avx512 && sq->d % 32 == 0);
  std::swap(folded->codes, codes);
  hnsw->storage = folded;
  delete sq;
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    T_LOG(INFO) << "tenann: HNSW over SQ8 codes searched with the query folded into the code ranges ("
                << (folded->wide ? "AVX-512" : "AVX2") << ")";
  }
}

}  // namespace tenann

#else  // !__x86_64__

namespace tenann {

// The kernels are x86 only: elsewhere faiss' own distance computer serves.
void FoldSq8Storage(faiss::Index*) {}

}  // namespace tenann

#endif
