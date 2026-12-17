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

struct FoldedSq8Computer final : faiss::FlatCodesDistanceComputer {
  const faiss::IndexScalarQuantizer& ix;
  const size_t d;
  const float* vmin;
  const float* vdiff;
  const bool wide;
  std::vector<float> qf;
  float bias = 0;
  // faiss' own computer, for the code-to-code distances graph construction asks for; made on first use, so a
  // search, which never asks for them, does not pay for it.
  std::unique_ptr<faiss::FlatCodesDistanceComputer> stock;

  FoldedSq8Computer(const faiss::IndexScalarQuantizer& ix, bool wide)
      : faiss::FlatCodesDistanceComputer(ix.codes.data(), ix.code_size),
        ix(ix),
        d(ix.d),
        vmin(ix.sq.trained.data()),
        vdiff(ix.sq.trained.data() + ix.d),
        wide(wide),
        qf(ix.d) {}

  void set_query(const float* x) override {
    double b = 0;
    for (size_t j = 0; j < d; ++j) {
      qf[j] = x[j] * vdiff[j] / 255.0f;
      b += static_cast<double>(x[j]) * (vmin[j] + 0.5f * vdiff[j] / 255.0f);
    }
    bias = static_cast<float>(b);
  }

  float distance_to_code(const uint8_t* code) override {
    return bias + (wide ? Dot1Avx512(code, qf.data(), d) : Dot1Avx2(code, qf.data(), d));
  }

  void distances_batch_4(const idx_t i0, const idx_t i1, const idx_t i2, const idx_t i3, float& d0, float& d1,
                         float& d2, float& d3) override {
    const uint8_t* c[4] = {codes + i0 * code_size, codes + i1 * code_size, codes + i2 * code_size,
                           codes + i3 * code_size};
    float o[4];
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
  FoldedSq8Storage(const faiss::IndexScalarQuantizer& o, bool wide) : faiss::IndexScalarQuantizer(o), wide(wide) {}
  faiss::FlatCodesDistanceComputer* get_FlatCodesDistanceComputer() const override {
    return new FoldedSq8Computer(*this, wide);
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
  if (sq->sq.qtype != faiss::ScalarQuantizer::QT_8bit || sq->metric_type != faiss::METRIC_INNER_PRODUCT ||
      !sq->is_trained || sq->d % 16 != 0 || sq->sq.trained.size() != 2 * sq->d) {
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
