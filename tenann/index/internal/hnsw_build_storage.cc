/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#include "tenann/index/internal/hnsw_build_storage.h"

#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "faiss/impl/DistanceComputer.h"
#include "faiss/impl/FaissAssert.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/arm_dotprod.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace tenann {

namespace {

using L2U8Fn = int64_t (*)(const uint8_t*, const uint8_t*, size_t);
using L2U8x4Fn = void (*)(const uint8_t*, const uint8_t* const*, size_t, int64_t*);

int64_t L2U8Scalar(const uint8_t* a, const uint8_t* b, size_t d) {
  int64_t r = 0;
  for (size_t i = 0; i < d; i++) {
    int t = int(a[i]) - int(b[i]);
    r += t * t;
  }
  return r;
}

void L2U8x4Scalar(const uint8_t* q, const uint8_t* const* y, size_t d, int64_t* out) {
  for (int k = 0; k < 4; k++) out[k] = L2U8Scalar(q, y[k], d);
}

// 32-bit lanes stay exact: a lane gains at most 2 * 255^2 per step, 4 * 255^2 on ARM, and each
// kernel folds its lanes into int64 every kFlushDims dimensions.
[[maybe_unused]] constexpr size_t kFlushDims = 8192;

#if defined(__x86_64__)
__attribute__((target("avx2"))) inline int64_t HsumAvx2(__m256i v) {
  __m256i lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v));
  __m256i hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1));
  __m256i s = _mm256_add_epi64(lo, hi);
  __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  return _mm_cvtsi128_si64(s2) + _mm_extract_epi64(s2, 1);
}

__attribute__((target("avx2"))) inline __m256i SqDiffAvx2(__m128i a, __m128i b) {
  __m256i x = _mm256_sub_epi16(_mm256_cvtepu8_epi16(a), _mm256_cvtepu8_epi16(b));
  return _mm256_madd_epi16(x, x);
}

__attribute__((target("avx2"))) int64_t L2U8Avx2(const uint8_t* a, const uint8_t* b, size_t d) {
  int64_t r = 0;
  size_t i = 0;
  while (i + 16 <= d) {
    __m256i acc = _mm256_setzero_si256();
    size_t end = std::min(d - d % 16, i + kFlushDims);
    for (; i < end; i += 16) {
      acc = _mm256_add_epi32(acc, SqDiffAvx2(_mm_loadu_si128((const __m128i*)(a + i)),
                                             _mm_loadu_si128((const __m128i*)(b + i))));
    }
    r += HsumAvx2(acc);
  }
  return r + L2U8Scalar(a + i, b + i, d - i);
}

// Four candidates against one query in a single pass: the four rows' loads are issued together, so
// more of the (random, latency-bound) reads are in flight at once.
__attribute__((target("avx2"))) void L2U8x4Avx2(const uint8_t* q, const uint8_t* const* y, size_t d,
                                                int64_t* out) {
  for (int k = 0; k < 4; k++) out[k] = 0;
  size_t i = 0;
  while (i + 16 <= d) {
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
    size_t end = std::min(d - d % 16, i + kFlushDims);
    for (; i < end; i += 16) {
      __m128i vq = _mm_loadu_si128((const __m128i*)(q + i));
      a0 = _mm256_add_epi32(a0, SqDiffAvx2(vq, _mm_loadu_si128((const __m128i*)(y[0] + i))));
      a1 = _mm256_add_epi32(a1, SqDiffAvx2(vq, _mm_loadu_si128((const __m128i*)(y[1] + i))));
      a2 = _mm256_add_epi32(a2, SqDiffAvx2(vq, _mm_loadu_si128((const __m128i*)(y[2] + i))));
      a3 = _mm256_add_epi32(a3, SqDiffAvx2(vq, _mm_loadu_si128((const __m128i*)(y[3] + i))));
    }
    out[0] += HsumAvx2(a0);
    out[1] += HsumAvx2(a1);
    out[2] += HsumAvx2(a2);
    out[3] += HsumAvx2(a3);
  }
  for (int k = 0; k < 4; k++) out[k] += L2U8Scalar(q + i, y[k] + i, d - i);
}

__attribute__((target("avx512f,avx512bw"))) inline __m512i SqDiffAvx512(__m256i a, __m256i b) {
  __m512i x = _mm512_sub_epi16(_mm512_cvtepu8_epi16(a), _mm512_cvtepu8_epi16(b));
  return _mm512_madd_epi16(x, x);
}

__attribute__((target("avx512f,avx512bw"))) inline int64_t HsumAvx512(__m512i v) {
  __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v));
  __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v, 1));
  return _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi));
}

__attribute__((target("avx512f,avx512bw"))) int64_t L2U8Avx512(const uint8_t* a, const uint8_t* b,
                                                               size_t d) {
  int64_t r = 0;
  size_t i = 0;
  while (i + 32 <= d) {
    __m512i acc = _mm512_setzero_si512();
    size_t end = std::min(d - d % 32, i + kFlushDims);
    for (; i < end; i += 32) {
      acc = _mm512_add_epi32(acc, SqDiffAvx512(_mm256_loadu_si256((const __m256i*)(a + i)),
                                               _mm256_loadu_si256((const __m256i*)(b + i))));
    }
    r += HsumAvx512(acc);
  }
  return r + L2U8Scalar(a + i, b + i, d - i);
}

__attribute__((target("avx512f,avx512bw"))) void L2U8x4Avx512(const uint8_t* q,
                                                              const uint8_t* const* y, size_t d,
                                                              int64_t* out) {
  for (int k = 0; k < 4; k++) out[k] = 0;
  size_t i = 0;
  while (i + 32 <= d) {
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    size_t end = std::min(d - d % 32, i + kFlushDims);
    for (; i < end; i += 32) {
      __m256i vq = _mm256_loadu_si256((const __m256i*)(q + i));
      a0 = _mm512_add_epi32(a0, SqDiffAvx512(vq, _mm256_loadu_si256((const __m256i*)(y[0] + i))));
      a1 = _mm512_add_epi32(a1, SqDiffAvx512(vq, _mm256_loadu_si256((const __m256i*)(y[1] + i))));
      a2 = _mm512_add_epi32(a2, SqDiffAvx512(vq, _mm256_loadu_si256((const __m256i*)(y[2] + i))));
      a3 = _mm512_add_epi32(a3, SqDiffAvx512(vq, _mm256_loadu_si256((const __m256i*)(y[3] + i))));
    }
    out[0] += HsumAvx512(a0);
    out[1] += HsumAvx512(a1);
    out[2] += HsumAvx512(a2);
    out[3] += HsumAvx512(a3);
  }
  for (int k = 0; k < 4; k++) out[k] += L2U8Scalar(q + i, y[k] + i, d - i);
}
#elif defined(__aarch64__)
// Adds the squares of 16 byte differences to four sums.
inline uint32x4_t AddSqDiffNeon(uint32x4_t acc, uint8x16_t a, uint8x16_t b) {
  const uint8x16_t t = vabdq_u8(a, b);
  acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(t), vget_low_u8(t)));
  return vpadalq_u16(acc, vmull_high_u8(t, t));
}

int64_t L2U8Neon(const uint8_t* a, const uint8_t* b, size_t d) {
  int64_t r = 0;
  size_t i = 0;
  while (i + 32 <= d) {
    uint32x4_t s0 = vdupq_n_u32(0), s1 = s0;  // two sums: a step waits for the one before it
    size_t end = std::min(d - d % 32, i + kFlushDims);
    for (; i < end; i += 32) {
      s0 = AddSqDiffNeon(s0, vld1q_u8(a + i), vld1q_u8(b + i));
      s1 = AddSqDiffNeon(s1, vld1q_u8(a + i + 16), vld1q_u8(b + i + 16));
    }
    r += static_cast<int64_t>(vaddlvq_u32(s0) + vaddlvq_u32(s1));
  }
  for (; i + 16 <= d; i += 16) {
    r += static_cast<int64_t>(
        vaddlvq_u32(AddSqDiffNeon(vdupq_n_u32(0), vld1q_u8(a + i), vld1q_u8(b + i))));
  }
  return r + L2U8Scalar(a + i, b + i, d - i);
}

void L2U8x4Neon(const uint8_t* q, const uint8_t* const* y, size_t d, int64_t* out) {
  for (int k = 0; k < 4; k++) out[k] = 0;
  size_t i = 0;
  while (i + 16 <= d) {
    uint32x4_t s0 = vdupq_n_u32(0), s1 = s0, s2 = s0, s3 = s0;
    size_t end = std::min(d - d % 16, i + kFlushDims);
    for (; i < end; i += 16) {
      const uint8x16_t vq = vld1q_u8(q + i);
      s0 = AddSqDiffNeon(s0, vq, vld1q_u8(y[0] + i));
      s1 = AddSqDiffNeon(s1, vq, vld1q_u8(y[1] + i));
      s2 = AddSqDiffNeon(s2, vq, vld1q_u8(y[2] + i));
      s3 = AddSqDiffNeon(s3, vq, vld1q_u8(y[3] + i));
    }
    out[0] += static_cast<int64_t>(vaddlvq_u32(s0));
    out[1] += static_cast<int64_t>(vaddlvq_u32(s1));
    out[2] += static_cast<int64_t>(vaddlvq_u32(s2));
    out[3] += static_cast<int64_t>(vaddlvq_u32(s3));
  }
  for (int k = 0; k < 4; k++) out[k] += L2U8Scalar(q + i, y[k] + i, d - i);
}

TENANN_ARM_DOTPROD inline uint32x4_t AddSqDiffDotprod(uint32x4_t acc, uint8x16_t a, uint8x16_t b) {
  const uint8x16_t t = vabdq_u8(a, b);
  return vdotq_u32(acc, t, t);
}

TENANN_ARM_DOTPROD int64_t L2U8Dotprod(const uint8_t* a, const uint8_t* b, size_t d) {
  int64_t r = 0;
  size_t i = 0;
  while (i + 32 <= d) {
    uint32x4_t s0 = vdupq_n_u32(0), s1 = s0;  // two sums: a step waits for the one before it
    size_t end = std::min(d - d % 32, i + kFlushDims);
    for (; i < end; i += 32) {
      s0 = AddSqDiffDotprod(s0, vld1q_u8(a + i), vld1q_u8(b + i));
      s1 = AddSqDiffDotprod(s1, vld1q_u8(a + i + 16), vld1q_u8(b + i + 16));
    }
    r += static_cast<int64_t>(vaddlvq_u32(s0) + vaddlvq_u32(s1));
  }
  for (; i + 16 <= d; i += 16) {
    r += static_cast<int64_t>(
        vaddlvq_u32(AddSqDiffDotprod(vdupq_n_u32(0), vld1q_u8(a + i), vld1q_u8(b + i))));
  }
  return r + L2U8Scalar(a + i, b + i, d - i);
}

TENANN_ARM_DOTPROD void L2U8x4Dotprod(const uint8_t* q, const uint8_t* const* y, size_t d,
                                      int64_t* out) {
  for (int k = 0; k < 4; k++) out[k] = 0;
  size_t i = 0;
  while (i + 16 <= d) {
    uint32x4_t s0 = vdupq_n_u32(0), s1 = s0, s2 = s0, s3 = s0;
    size_t end = std::min(d - d % 16, i + kFlushDims);
    for (; i < end; i += 16) {
      const uint8x16_t vq = vld1q_u8(q + i);
      s0 = AddSqDiffDotprod(s0, vq, vld1q_u8(y[0] + i));
      s1 = AddSqDiffDotprod(s1, vq, vld1q_u8(y[1] + i));
      s2 = AddSqDiffDotprod(s2, vq, vld1q_u8(y[2] + i));
      s3 = AddSqDiffDotprod(s3, vq, vld1q_u8(y[3] + i));
    }
    out[0] += static_cast<int64_t>(vaddlvq_u32(s0));
    out[1] += static_cast<int64_t>(vaddlvq_u32(s1));
    out[2] += static_cast<int64_t>(vaddlvq_u32(s2));
    out[3] += static_cast<int64_t>(vaddlvq_u32(s3));
  }
  for (int k = 0; k < 4; k++) out[k] += L2U8Scalar(q + i, y[k] + i, d - i);
}
#endif

struct Kernels {
  L2U8Fn one;
  L2U8x4Fn four;
};

// The SIMD levels, best first.
#if defined(__x86_64__)
constexpr const char* kSimdLevels[] = {"avx512", "avx2"};
#elif defined(__aarch64__)
constexpr const char* kSimdLevels[] = {"dotprod", "neon"};
#else
constexpr const char* kSimdLevels[] = {"scalar"};
#endif

// The kernels of |level| (one of kSimdLevels, or "scalar"), if this CPU has the level.
bool KernelsFor(const std::string& level, Kernels* out) {
#if defined(__x86_64__)
  __builtin_cpu_init();
  if (level == "avx512") {
    if (!__builtin_cpu_supports("avx512bw")) return false;
    *out = {L2U8Avx512, L2U8x4Avx512};
    return true;
  }
  if (level == "avx2") {
    if (!__builtin_cpu_supports("avx2")) return false;
    *out = {L2U8Avx2, L2U8x4Avx2};
    return true;
  }
#elif defined(__aarch64__)
  if (level == "dotprod") {
    if (!CpuHasDotprod()) return false;
    *out = {L2U8Dotprod, L2U8x4Dotprod};
    return true;
  }
  if (level == "neon") {
    *out = {L2U8Neon, L2U8x4Neon};
    return true;
  }
#endif
  if (level == "scalar") {
    *out = {L2U8Scalar, L2U8x4Scalar};
    return true;
  }
  return false;
}

Kernels PickKernels() {
  Kernels k{L2U8Scalar, L2U8x4Scalar};
  for (const char* level : kSimdLevels) {
    if (KernelsFor(level, &k)) break;
  }
  return k;
}

const Kernels& GetKernels() {
  static const Kernels kernels = PickKernels();
  return kernels;
}

// Without a SIMD kernel the 8-bit distance is slower than faiss's float one, so the build stays
// float.
bool HasInt8Kernel() { return GetKernels().one != L2U8Scalar; }

// Clips to the 8-bit range. NaN encodes as 0 and the infinities as the ends, so no value is
// undefined to convert; Encode() turns the 8-bit build off for rows that hold them anyway.
inline uint8_t EncodeValue(float v, float lo, float scale) {
  const float c = (v - lo) * scale;
  if (!(c > 0.0f)) return 0;
  if (c >= 255.0f) return 255;
  return static_cast<uint8_t>(std::nearbyint(c));
}

// The least and the largest value of a row, NaN aside. In lanes: a minimum over floats does not
// vectorize by itself.
void RowExtremes(const float* x, size_t d, float* low, float* high) {
  constexpr size_t kLanes = 8;
  float lo[kLanes], hi[kLanes];
  std::fill(lo, lo + kLanes, std::numeric_limits<float>::infinity());
  std::fill(hi, hi + kLanes, -std::numeric_limits<float>::infinity());
  size_t i = 0;
  for (; i + kLanes <= d; i += kLanes) {
    for (size_t t = 0; t < kLanes; t++) {
      const float v = x[i + t];
      lo[t] = v < lo[t] ? v : lo[t];
      hi[t] = v > hi[t] ? v : hi[t];
    }
  }
  for (; i < d; i++) {
    lo[0] = x[i] < lo[0] ? x[i] : lo[0];
    hi[0] = x[i] > hi[0] ? x[i] : hi[0];
  }
  *low = *std::min_element(lo, lo + kLanes);
  *high = *std::max_element(hi, hi + kLanes);
}

// The 8-bit range of a batch: the least and the largest value of its rows, each row multiplied by
// what |factor| gives for it. No row is clipped, however far out: a clipped row seems close to rows
// it is far from, and draws the links of the whole graph. Where a few rows, or one value of every
// row, stretch the range until the rest has only a few codes left, CodesTooCoarse() ends the 8-bit
// build. Returns false if the rows hold no finite value.
template <class Factor>
bool BatchRange(const float* x, size_t rows, size_t d, Factor factor, float* lo, float* hi) {
  float mn = std::numeric_limits<float>::infinity(), mx = -std::numeric_limits<float>::infinity();
#pragma omp parallel for reduction(min : mn) reduction(max : mx)
  for (size_t r = 0; r < rows; r++) {
    float low, high;
    RowExtremes(x + r * d, d, &low, &high);
    const float f = factor(r);
    mn = std::min(mn, f == 0 ? 0 : low * f);
    mx = std::max(mx, f == 0 ? 0 : high * f);
  }
  *lo = mn;
  *hi = mx;
  return mn <= mx;
}

// The length of a row, summed in double: the squares of large or small values leave a float's
// range.
float RowLength(const float* x, size_t d) {
  double sum = 0;
#pragma omp simd reduction(+ : sum)
  for (size_t i = 0; i < d; i++) sum += static_cast<double>(x[i]) * x[i];
  return static_cast<float>(std::sqrt(sum));
}

// What a row is multiplied by to give its direction, a row of length 1; 0 for a row that has none:
// a zero row, or one whose length or its inverse is no finite float.
float DirectionFactor(float length) {
  const float factor = 1 / length;
  return std::isfinite(factor) ? factor : 0;
}

// Build distances from the 8-bit codes, in the units of the float rows.
//
// L2: the codes are of the rows, and give their squared distance.
//
// Inner product: the product of the rows as they are, lengths included, taken apart as
// x.y = |x| |y| (1 - |x' - y'|^2 / 2), where x' = x / |x| is a row's direction. The codes are of
// the directions, and the length follows them as a float. Codes of the rows themselves would share
// one range, and leave the short rows a few codes each where some rows are much longer.
template <bool kInnerProduct>
class Int8DistanceComputer : public faiss::DistanceComputer {
 public:
  Int8DistanceComputer(const uint8_t* codes, size_t stride, const float* xb, size_t n, size_t d,
                       float lo, float scale)
      : codes_(codes),
        stride_(stride),
        xb_(xb),
        n_(n),
        d_(d),
        lo_(lo),
        scale_(scale),
        unit_((kInnerProduct ? 0.5f : 1.0f) / (scale * scale)),
        k_(GetKernels()) {
    // The build only compares distances of one scale, so where the square of a very small or very
    // large step is no normal float the integer distances serve as they are. Directions have no
    // such steps.
    if (!kInnerProduct && !std::isnormal(unit_)) unit_ = 1.0f;
  }

  void set_query(const float* x) override {
    // The build queries with rows of the storage itself; use their codes as they are.
    if (x >= xb_ && x < xb_ + n_ * d_ && static_cast<size_t>(x - xb_) % d_ == 0) {
      q_ = codes_ + static_cast<size_t>(x - xb_) / d_ * stride_;
      if (kInnerProduct) q_length_ = Length(q_);
      return;
    }
    float factor = 1;
    if (kInnerProduct) {
      q_length_ = RowLength(x, d_);
      factor = DirectionFactor(q_length_);
    }
    qbuf_.resize(d_);
    for (size_t i = 0; i < d_; i++) qbuf_[i] = EncodeValue(x[i] * factor, lo_, scale_);
    q_ = qbuf_.data();
  }

  float operator()(faiss::idx_t i) override {
    const uint8_t* y = codes_ + i * stride_;
    return Distance(k_.one(q_, y, d_), q_length_, y);
  }

  void distances_batch_4(const faiss::idx_t idx0, const faiss::idx_t idx1, const faiss::idx_t idx2,
                         const faiss::idx_t idx3, float& dis0, float& dis1, float& dis2,
                         float& dis3) override {
    const uint8_t* y[4] = {codes_ + idx0 * stride_, codes_ + idx1 * stride_,
                           codes_ + idx2 * stride_, codes_ + idx3 * stride_};
    int64_t r[4];
    k_.four(q_, y, d_, r);
    dis0 = Distance(r[0], q_length_, y[0]);
    dis1 = Distance(r[1], q_length_, y[1]);
    dis2 = Distance(r[2], q_length_, y[2]);
    dis3 = Distance(r[3], q_length_, y[3]);
  }

  float symmetric_dis(faiss::idx_t i, faiss::idx_t j) override {
    const uint8_t *x = codes_ + i * stride_, *y = codes_ + j * stride_;
    return Distance(k_.one(x, y, d_), kInnerProduct ? Length(x) : 0, y);
  }

 private:
  float Length(const uint8_t* codes) const {
    float length;
    memcpy(&length, codes + d_, sizeof(length));
    return length;
  }
  float Distance(int64_t squared, float x_length, const uint8_t* y) const {
    if (kInnerProduct) return x_length * Length(y) * (1 - squared * unit_);
    return squared * unit_;
  }

  const uint8_t* codes_;
  size_t stride_;
  const float* xb_;
  size_t n_;
  size_t d_;
  float lo_;
  float scale_;
  float unit_;
  const Kernels& k_;
  const uint8_t* q_ = nullptr;
  float q_length_ = 0;
  std::vector<uint8_t> qbuf_;
};

#ifdef MAP_NORESERVE
constexpr int kMapFlags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
#else
constexpr int kMapFlags = MAP_PRIVATE | MAP_ANONYMOUS;
#endif

size_t PageAlign(size_t bytes) {
  static const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  return (bytes + page - 1) / page * page;
}

// Grows a block to |new_bytes|, keeping its contents. With an accountant it is a mapping charged
// to it: pages are committed only when touched, and growth moves page tables instead of copying.
uint8_t* GrowBlock(uint8_t* old, size_t old_bytes, size_t new_bytes, MemoryAccountant* accountant) {
  if (accountant == nullptr) {
    void* p = realloc(old, new_bytes);
    T_CHECK(p != nullptr) << "failed to allocate " << new_bytes << " bytes for HNSW build storage";
    return static_cast<uint8_t*>(p);
  }
  old_bytes = PageAlign(old_bytes);
  new_bytes = PageAlign(new_bytes);
  void* p;
  if (old == nullptr) {
    accountant->Charge(static_cast<int64_t>(new_bytes));
    p = mmap(nullptr, new_bytes, PROT_READ | PROT_WRITE, kMapFlags, -1, 0);
    if (p == MAP_FAILED) accountant->Release(static_cast<int64_t>(new_bytes));
  } else {
#if defined(__linux__)
    accountant->Charge(static_cast<int64_t>(new_bytes - old_bytes));
    p = mremap(old, old_bytes, new_bytes, MREMAP_MAYMOVE);
    if (p == MAP_FAILED) accountant->Release(static_cast<int64_t>(new_bytes - old_bytes));
#else
    // Both blocks are mapped while the rows are copied, so both are charged until the old one goes.
    accountant->Charge(static_cast<int64_t>(new_bytes));
    p = mmap(nullptr, new_bytes, PROT_READ | PROT_WRITE, kMapFlags, -1, 0);
    if (p == MAP_FAILED) {
      accountant->Release(static_cast<int64_t>(new_bytes));
    } else {
      memcpy(p, old, old_bytes);
      munmap(old, old_bytes);
      accountant->Release(static_cast<int64_t>(old_bytes));
    }
#endif
  }
  T_CHECK(p != MAP_FAILED) << "failed to map " << new_bytes << " bytes for HNSW build storage";
  return static_cast<uint8_t*>(p);
}

// Shrinks a block to |new_bytes|, keeping its first |new_bytes|. Returns null for an empty block.
uint8_t* ShrinkBlock(uint8_t* p, size_t old_bytes, size_t new_bytes, MemoryAccountant* accountant) {
  if (p == nullptr) return nullptr;
  if (accountant == nullptr) {
    if (new_bytes == 0) {
      free(p);
      return nullptr;
    }
    void* q = realloc(p, new_bytes);
    return q != nullptr ? static_cast<uint8_t*>(q) : p;  // a failed shrink keeps the larger block
  }
  old_bytes = PageAlign(old_bytes);
  new_bytes = PageAlign(new_bytes);
  if (new_bytes >= old_bytes) return p;
  munmap(p + new_bytes, old_bytes - new_bytes);
  accountant->Release(static_cast<int64_t>(old_bytes - new_bytes));
  return new_bytes == 0 ? nullptr : p;
}

void FreeBlock(uint8_t* p, size_t bytes, MemoryAccountant* accountant) {
  if (p == nullptr) return;
  if (accountant == nullptr) {
    free(p);
    return;
  }
  munmap(p, PageAlign(bytes));
  accountant->Release(static_cast<int64_t>(PageAlign(bytes)));
}

}  // namespace

namespace hnsw_build_internal {
bool L2U8WithLevel(const char* level, const uint8_t* q, const uint8_t* const* y, size_t d,
                   int64_t* one, int64_t* four) {
  Kernels k;
  if (!KernelsFor(level, &k)) return false;
  *one = k.one(q, y[0], d);
  k.four(q, y, d, four);
  return true;
}
}  // namespace hnsw_build_internal

HnswBuildStorage::HnswBuildStorage(faiss::idx_t d, faiss::MetricType metric,
                                   MemoryAccountantPtr accountant, bool int8_build)
    : faiss::IndexFlat(d, metric),
      accountant_(std::move(accountant)),
      int8_stride_(d + (metric == faiss::METRIC_INNER_PRODUCT ? sizeof(float) : 0)) {
  int8_on_ = int8_build && (metric == faiss::METRIC_L2 || metric == faiss::METRIC_INNER_PRODUCT) &&
             HasInt8Kernel();
}

HnswBuildStorage::~HnswBuildStorage() { FreeRows(); }

// The index may be destroyed long after its build (an index cache), on any thread, so a throwing
// accountant must not escape the destructor.
void HnswBuildStorage::FreeRows() noexcept {
  codes = faiss::MaybeOwnedVector<uint8_t>();
  uint8_t* rows = rows_;
  uint8_t* int8 = int8_;
  const size_t rows_bytes = capacity_ * code_size, int8_bytes = int8_capacity_ * int8_stride_;
  rows_ = nullptr;
  int8_ = nullptr;
  capacity_ = 0;
  int8_capacity_ = 0;
  try {
    FreeBlock(int8, int8_bytes, accountant_.get());
    FreeBlock(rows, rows_bytes, accountant_.get());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tenann: releasing HNSW build storage failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "tenann: releasing HNSW build storage failed\n");
  }
}

void HnswBuildStorage::Reserve(size_t rows) {
  if (rows > capacity_) {
    // A mapping grows without copying, so it grows in small steps and is charged little beyond what
    // it holds; the heap may copy on growth, so it doubles.
    const size_t step =
        std::max(accountant_ ? capacity_ / 8 : capacity_, static_cast<size_t>(4096));
    const size_t cap = std::max(rows, capacity_ + step);
    rows_ = GrowBlock(rows_, capacity_ * code_size, cap * code_size, accountant_.get());
    capacity_ = cap;
    SyncView();
  }
  if (int8_on_ && int8_capacity_ < capacity_) {
    try {
      int8_ = GrowBlock(int8_, int8_capacity_ * int8_stride_, capacity_ * int8_stride_,
                        accountant_.get());
      int8_capacity_ = capacity_;
    } catch (...) {
      // The 8-bit copy only speeds the build up: without room for it the build goes on in float.
      // Whatever is thrown: a failed T_CHECK's error can't be caught as a std::exception.
      T_LOG(WARNING) << "HNSW build: no room for the 8-bit copy of the rows, building with float "
                        "distances";
      DropInt8();
    }
  }
}

void HnswBuildStorage::SyncView() {
  codes = faiss::MaybeOwnedVector<uint8_t>::create_view(rows_, ntotal * code_size, nullptr);
}

float* HnswBuildStorage::StageRow() {
  Reserve(ntotal + num_staged_ + 1);
  return xb() + (ntotal + num_staged_++) * d;
}

void HnswBuildStorage::add(faiss::idx_t n, const float* x) {
  if (n == 0) return;
  if (x == staged_data()) {
    T_CHECK_LE(n, num_staged_);
    num_staged_ -= n;
  } else {
    T_CHECK_EQ(num_staged_, 0) << "rows can't be added while other rows are staged";
    Reserve(ntotal + n);
    memcpy(xb() + ntotal * d, x, n * code_size);
  }
  if (int8_on_) Encode(ntotal, ntotal + n);
  ntotal += n;
  SyncView();
}

void HnswBuildStorage::reset() {
  FreeRows();
  ntotal = 0;
  num_staged_ = 0;
  has_range_ = false;
}

faiss::DistanceComputer* HnswBuildStorage::get_distance_computer() const {
  if (int8_on_ && ntotal > 0) {
    int8_used_.store(true, std::memory_order_relaxed);
    if (metric_type == faiss::METRIC_INNER_PRODUCT) {
      return new Int8DistanceComputer<true>(int8_, int8_stride_, xb(), ntotal, d, lo_, scale_);
    }
    return new Int8DistanceComputer<false>(int8_, int8_stride_, xb(), ntotal, d, lo_, scale_);
  }
  return faiss::IndexFlat::get_distance_computer();
}

void HnswBuildStorage::FinishBuild() {
  T_CHECK_EQ(num_staged_, 0) << "staged rows must be added before the build finishes";
  DropInt8();
  if (capacity_ == static_cast<size_t>(ntotal)) return;
  rows_ = ShrinkBlock(rows_, capacity_ * code_size, ntotal * code_size, accountant_.get());
  capacity_ = rows_ != nullptr ? ntotal : 0;
  SyncView();
}

size_t HnswBuildStorage::remove_ids(const faiss::IDSelector&) {
  FAISS_THROW_MSG("HnswBuildStorage does not support remove_ids");
}

void HnswBuildStorage::merge_from(faiss::Index&, faiss::idx_t) {
  FAISS_THROW_MSG("HnswBuildStorage does not support merge_from");
}

void HnswBuildStorage::add_sa_codes(faiss::idx_t, const uint8_t*, const faiss::idx_t*) {
  FAISS_THROW_MSG("HnswBuildStorage does not support add_sa_codes");
}

void HnswBuildStorage::DropInt8() noexcept {
  uint8_t* p = int8_;
  const size_t bytes = int8_capacity_ * int8_stride_;
  int8_ = nullptr;
  int8_capacity_ = 0;
  int8_on_ = false;
  try {
    FreeBlock(p, bytes, accountant_.get());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tenann: releasing the HNSW 8-bit build copy failed: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "tenann: releasing the HNSW 8-bit build copy failed\n");
  }
}

bool HnswBuildStorage::Int8BuildSupported() { return HasInt8Kernel(); }

void HnswBuildStorage::Encode(size_t from, size_t to) {
  const bool inner_product = metric_type == faiss::METRIC_INNER_PRODUCT;
  float mn, mx;
  const float* x = xb() + from * d;
  if (inner_product) {
#pragma omp parallel for
    for (size_t r = from; r < to; r++) {
      const float length = RowLength(xb() + r * d, d);
      memcpy(int8_ + r * int8_stride_ + d, &length, sizeof(length));
    }
  }
  const auto factor = [&](size_t r) { return EncodeFactor(from + r); };
  if (!BatchRange(x, to - from, d, factor, &mn, &mx)) {
    T_LOG(WARNING) << "HNSW build: rows hold no finite value, building with float distances";
    DropInt8();
    return;
  }
  const float hi = lo_ + 255.0f / scale_;
  if (!has_range_ || mn < lo_ || mx > hi) {
    // Widen to cover both ranges and re-encode the rows already coded. A widening grows the span
    // by at least half, so a range that keeps drifting re-encodes the rows a few times per
    // tenfold growth, not once per batch.
    float new_lo = has_range_ ? std::min(mn, lo_) : mn;
    float new_hi = has_range_ ? std::max(mx, hi) : mx;
    const float span = std::max(new_hi - new_lo, 1e-20f);
    float margin = 0.05f * span;
    if (has_range_) margin = std::max(margin, 0.5f * (1.5f * (hi - lo_) - span));
    new_lo -= margin;
    new_hi += margin;
    if (!(std::isfinite(new_lo) && std::isfinite(new_hi) && new_hi > new_lo)) {
      T_LOG(WARNING) << "HNSW build: values too large for an 8-bit range, building with float "
                        "distances";
      DropInt8();
      return;
    }
    lo_ = new_lo;
    scale_ = 255.0f / (new_hi - new_lo);
    has_range_ = true;
    from = 0;
  }
  if (!EncodeRows(from, to)) {
    T_LOG(WARNING) << "HNSW build: a row holds a non-finite value, building with float distances";
    DropInt8();
  } else if (CodesTooCoarse(to)) {
    T_LOG(INFO) << "HNSW build: 8-bit codes can't tell the rows apart, building with float "
                   "distances";
    DropInt8();
  }
}

float HnswBuildStorage::EncodeFactor(size_t row) const {
  if (metric_type != faiss::METRIC_INNER_PRODUCT) return 1;
  float length;
  memcpy(&length, int8_ + row * int8_stride_ + d, sizeof(length));
  return DirectionFactor(length);
}

bool HnswBuildStorage::CodesTooCoarse(size_t rows) const {
  // Few rows can be close together by chance; a later batch asks again.
  constexpr size_t kMinRows = 1000, kQueries = 64, kCandidates = 2048;
  // Rounding leaves the squared distance of two rows D code steps apart off by about 0.8 / D of
  // itself, and the graph is made of near rows. So near rows are what has to be this many steps
  // apart, 5% off: rows drawn at random say nothing about them where one value has a much wider
  // range than the others, which then share a code or two.
  constexpr int64_t kMinSteps = 16;
  if (rows < kMinRows) return false;
  const Kernels& kernels = GetKernels();
  std::mt19937_64 rng(rows);  // the same rows get the same answer
  size_t candidates[kCandidates];
  for (size_t& c : candidates) c = rng() % rows;
  size_t queries = 0, close = 0;
  for (size_t i = 0; i < kQueries; i++) {
    const size_t q = rng() % rows;
    int64_t nearest = std::numeric_limits<int64_t>::max();
    for (size_t c : candidates) {
      const int64_t dis = kernels.one(int8_ + q * int8_stride_, int8_ + c * int8_stride_, d);
      if (dis >= nearest) continue;
      if (dis == 0 && SameEncodedRow(q, c)) continue;  // repeated rows say nothing
      nearest = dis;
    }
    if (nearest == std::numeric_limits<int64_t>::max()) continue;
    queries++;
    close += nearest < kMinSteps * kMinSteps;
  }
  return close * 2 > queries;
}

bool HnswBuildStorage::SameEncodedRow(size_t a, size_t b) const {
  const float *x = xb() + a * d, *y = xb() + b * d;
  if (metric_type != faiss::METRIC_INNER_PRODUCT) return memcmp(x, y, code_size) == 0;
  // Directions: two that come from rows of different lengths differ by rounding.
  const float fx = EncodeFactor(a), fy = EncodeFactor(b);
  for (size_t i = 0; i < static_cast<size_t>(d); i++) {
    if (std::abs(x[i] * fx - y[i] * fy) > 1e-6f) return false;
  }
  return true;
}

bool HnswBuildStorage::EncodeRows(size_t from, size_t to) {
  const float* x = xb();
  const float lo = lo_, scale = scale_;
  int bad = 0;
#pragma omp parallel for reduction(| : bad)
  for (size_t r = from; r < to; r++) {
    const float factor = EncodeFactor(r);
    uint8_t* codes = int8_ + r * int8_stride_;
    for (size_t i = 0; i < static_cast<size_t>(d); i++) {
      const float v = x[r * d + i];
      bad |= !std::isfinite(v);
      codes[i] = EncodeValue(v * factor, lo, scale);
    }
    if (metric_type == faiss::METRIC_INNER_PRODUCT) {
      float length;
      memcpy(&length, codes + d, sizeof(length));
      bad |= !std::isfinite(length);
    }
  }
  return bad == 0;
}

}  // namespace tenann
