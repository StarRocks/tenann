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

#if defined(__aarch64__)

#include <cstring>

#include "tenann/index/internal/arm_dotprod.h"

namespace tenann {
namespace {

inline float32x4x4_t LoadFloats(const float* p) {
  return {{vld1q_f32(p), vld1q_f32(p + 4), vld1q_f32(p + 8), vld1q_f32(p + 12)}};
}

// Bytes as floats. A table lookup puts each byte into a 32-bit lane of its own at once, where widening twice takes
// more instructions, of which most cores run one per cycle.
inline float32x4x4_t ToFloats(uint8x16_t b) {
  static const uint8_t kLanes[64] = {0,  255, 255, 255, 1,  255, 255, 255, 2,  255, 255, 255, 3,  255, 255, 255,
                                     4,  255, 255, 255, 5,  255, 255, 255, 6,  255, 255, 255, 7,  255, 255, 255,
                                     8,  255, 255, 255, 9,  255, 255, 255, 10, 255, 255, 255, 11, 255, 255, 255,
                                     12, 255, 255, 255, 13, 255, 255, 255, 14, 255, 255, 255, 15, 255, 255, 255};
  float32x4x4_t f;
  f.val[0] = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b, vld1q_u8(kLanes))));
  f.val[1] = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b, vld1q_u8(kLanes + 16))));
  f.val[2] = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b, vld1q_u8(kLanes + 32))));
  f.val[3] = vcvtq_f32_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b, vld1q_u8(kLanes + 48))));
  return f;
}

inline float32x4x4_t Zeros() {
  const float32x4_t z = vdupq_n_f32(0);
  return {{z, z, z, z}};
}

inline float Sum(const float32x4x4_t& a) {
  return vaddvq_f32(vaddq_f32(vaddq_f32(a.val[0], a.val[1]), vaddq_f32(a.val[2], a.val[3])));
}

float DotNeon(const uint8_t* c, const float* q, size_t d) {
  float32x4x4_t a = Zeros();
  for (size_t i = 0; i < d; i += 16) {
    const float32x4x4_t f = ToFloats(vld1q_u8(c + i));
    for (int t = 0; t < 4; ++t) a.val[t] = vfmaq_f32(a.val[t], f.val[t], vld1q_f32(q + i + 4 * t));
  }
  return Sum(a);
}

// Four rows with two sums each: with four, the registers do not hold them all.
void DotX4Neon(const uint8_t* const* c, const float* q, size_t d, float* out) {
  float32x4_t a[4][2];
  for (int k = 0; k < 4; ++k) a[k][0] = a[k][1] = vdupq_n_f32(0);
  for (size_t i = 0; i < d; i += 16) {
    const float32x4x4_t qv = LoadFloats(q + i);
    for (int k = 0; k < 4; ++k) {
      const float32x4x4_t f = ToFloats(vld1q_u8(c[k] + i));
      for (int t = 0; t < 4; ++t) a[k][t % 2] = vfmaq_f32(a[k][t % 2], f.val[t], qv.val[t]);
    }
  }
  for (int k = 0; k < 4; ++k) out[k] = vaddvq_f32(vaddq_f32(a[k][0], a[k][1]));
}

float L2Neon(const uint8_t* c, const float* z, const float* sc, size_t d) {
  float32x4x4_t a = Zeros();
  for (size_t i = 0; i < d; i += 16) {
    const float32x4x4_t f = ToFloats(vld1q_u8(c + i));
    for (int t = 0; t < 4; ++t) {
      const float32x4_t v = vfmsq_f32(vld1q_f32(z + i + 4 * t), f.val[t], vld1q_f32(sc + i + 4 * t));
      a.val[t] = vfmaq_f32(a.val[t], v, v);
    }
  }
  return Sum(a);
}

void L2X4Neon(const uint8_t* const* c, const float* z, const float* sc, size_t d, float* out) {
  float32x4_t a[4][2];
  for (int k = 0; k < 4; ++k) a[k][0] = a[k][1] = vdupq_n_f32(0);
  for (size_t i = 0; i < d; i += 16) {
    const float32x4x4_t zv = LoadFloats(z + i), sv = LoadFloats(sc + i);
    for (int k = 0; k < 4; ++k) {
      const float32x4x4_t f = ToFloats(vld1q_u8(c[k] + i));
      for (int t = 0; t < 4; ++t) {
        const float32x4_t v = vfmsq_f32(zv.val[t], f.val[t], sv.val[t]);
        a[k][t % 2] = vfmaq_f32(a[k][t % 2], v, v);
      }
    }
  }
  for (int k = 0; k < 4; ++k) out[k] = vaddvq_f32(vaddq_f32(a[k][0], a[k][1]));
}

float L2SymNeon(const uint8_t* c1, const uint8_t* c2, const float* sc, size_t d) {
  float32x4x4_t a = Zeros();
  for (size_t i = 0; i < d; i += 16) {
    const float32x4x4_t f = ToFloats(vabdq_u8(vld1q_u8(c1 + i), vld1q_u8(c2 + i)));
    for (int t = 0; t < 4; ++t) {
      const float32x4_t v = vmulq_f32(f.val[t], vld1q_f32(sc + i + 4 * t));
      a.val[t] = vfmaq_f32(a.val[t], v, v);
    }
  }
  return Sum(a);
}

float IPSymNeon(const uint8_t* c1, const uint8_t* c2, const float* sc, const float* off, size_t d) {
  float32x4x4_t a = Zeros();
  for (size_t i = 0; i < d; i += 16) {
    const float32x4x4_t f = ToFloats(vld1q_u8(c1 + i)), g = ToFloats(vld1q_u8(c2 + i));
    for (int t = 0; t < 4; ++t) {
      const float32x4_t sv = vld1q_f32(sc + i + 4 * t), ov = vld1q_f32(off + i + 4 * t);
      a.val[t] = vfmaq_f32(a.val[t], vfmaq_f32(ov, f.val[t], sv), vfmaq_f32(ov, g.val[t], sv));
    }
  }
  return Sum(a);
}

// Adds the products of 16 bytes and 16 int16 to two sets of int32 lanes: two products a lane, as in the AVX2 kernels,
// so that what bounds the multipliers there keeps these lanes below 2^31 too.
inline void AddProducts(uint8x16_t b, int16x8_t a0, int16x8_t a1, int32x4_t* s0, int32x4_t* s1) {
  const int16x8_t b0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(b)));
  const int16x8_t b1 = vreinterpretq_s16_u16(vmovl_high_u8(b));
  *s0 = vmlal_s16(*s0, vget_low_s16(b0), vget_low_s16(a0));
  *s1 = vmlal_high_s16(*s1, b0, a0);
  *s0 = vmlal_s16(*s0, vget_low_s16(b1), vget_low_s16(a1));
  *s1 = vmlal_high_s16(*s1, b1, a1);
}

inline float Sum(int32x4_t s0, int32x4_t s1) { return static_cast<float>(vaddlvq_s32(s0) + vaddlvq_s32(s1)); }

float DotI16Neon(const uint8_t* c, const int16_t* a, size_t d) {
  int32x4_t s0 = vdupq_n_s32(0), s1 = s0;
  for (size_t i = 0; i < d; i += 16) AddProducts(vld1q_u8(c + i), vld1q_s16(a + i), vld1q_s16(a + i + 8), &s0, &s1);
  return Sum(s0, s1);
}

void DotI16X4Neon(const uint8_t* const* c, const int16_t* a, size_t d, float* out) {
  int32x4_t s0[4], s1[4];
  for (int k = 0; k < 4; ++k) s0[k] = s1[k] = vdupq_n_s32(0);
  for (size_t i = 0; i < d; i += 16) {
    const int16x8_t a0 = vld1q_s16(a + i), a1 = vld1q_s16(a + i + 8);
    for (int k = 0; k < 4; ++k) AddProducts(vld1q_u8(c[k] + i), a0, a1, &s0[k], &s1[k]);
  }
  for (int k = 0; k < 4; ++k) out[k] = Sum(s0[k], s1[k]);
}

inline uint8x16_t LowNibbles(uint8x16_t b) { return vandq_u8(b, vdupq_n_u8(0x0F)); }
inline uint8x16_t HighNibbles(uint8x16_t b) { return vshrq_n_u8(b, 4); }

float Dot4bitNeon(const uint8_t* c, const int16_t* ae, const int16_t* ao, size_t half) {
  int32x4_t s0 = vdupq_n_s32(0), s1 = s0;
  for (size_t k = 0; k < half; k += 16) {
    const uint8x16_t b = vld1q_u8(c + k);
    AddProducts(LowNibbles(b), vld1q_s16(ae + k), vld1q_s16(ae + k + 8), &s0, &s1);
    AddProducts(HighNibbles(b), vld1q_s16(ao + k), vld1q_s16(ao + k + 8), &s0, &s1);
  }
  return Sum(s0, s1);
}

void Dot4bitX4Neon(const uint8_t* const* c, const int16_t* ae, const int16_t* ao, size_t half, float* out) {
  int32x4_t s0[4], s1[4];
  for (int i = 0; i < 4; ++i) s0[i] = s1[i] = vdupq_n_s32(0);
  for (size_t k = 0; k < half; k += 16) {
    const int16x8_t e0 = vld1q_s16(ae + k), e1 = vld1q_s16(ae + k + 8);
    const int16x8_t o0 = vld1q_s16(ao + k), o1 = vld1q_s16(ao + k + 8);
    for (int i = 0; i < 4; ++i) {
      const uint8x16_t b = vld1q_u8(c[i] + k);
      AddProducts(LowNibbles(b), e0, e1, &s0[i], &s1[i]);
      AddProducts(HighNibbles(b), o0, o1, &s0[i], &s1[i]);
    }
  }
  for (int i = 0; i < 4; ++i) out[i] = Sum(s0[i], s1[i]);
}

// Adds the squares of nibbles b times their scales.
inline void AddScaledSquares(uint8x16_t b, const float* s, float32x4x4_t* a) {
  const float32x4x4_t f = ToFloats(b);
  for (int t = 0; t < 4; ++t) {
    const float32x4_t v = vmulq_f32(f.val[t], vld1q_f32(s + 4 * t));
    a->val[t] = vfmaq_f32(a->val[t], v, v);
  }
}

float Norm4bitNeon(const uint8_t* c, const float* se, const float* so, size_t half) {
  float32x4x4_t a = Zeros();
  for (size_t k = 0; k < half; k += 16) {
    const uint8x16_t b = vld1q_u8(c + k);
    AddScaledSquares(LowNibbles(b), se + k, &a);
    AddScaledSquares(HighNibbles(b), so + k, &a);
  }
  return Sum(a);
}

inline void AddDecodedProducts(uint8x16_t b1, uint8x16_t b2, const float* s, const float* o, float32x4x4_t* a) {
  const float32x4x4_t f = ToFloats(b1), g = ToFloats(b2);
  for (int t = 0; t < 4; ++t) {
    const float32x4_t sv = vld1q_f32(s + 4 * t), ov = vld1q_f32(o + 4 * t);
    a->val[t] = vfmaq_f32(a->val[t], vfmaq_f32(ov, f.val[t], sv), vfmaq_f32(ov, g.val[t], sv));
  }
}

float Sym4bitNeon(const uint8_t* c1, const uint8_t* c2, const float* se, const float* so, const float* oe,
                  const float* oo, size_t half, bool l2) {
  float32x4x4_t a = Zeros();
  for (size_t k = 0; k < half; k += 16) {
    const uint8x16_t b1 = vld1q_u8(c1 + k), b2 = vld1q_u8(c2 + k);
    if (l2) {
      AddScaledSquares(vabdq_u8(LowNibbles(b1), LowNibbles(b2)), se + k, &a);
      AddScaledSquares(vabdq_u8(HighNibbles(b1), HighNibbles(b2)), so + k, &a);
    } else {
      AddDecodedProducts(LowNibbles(b1), LowNibbles(b2), se + k, oe + k, &a);
      AddDecodedProducts(HighNibbles(b1), HighNibbles(b2), so + k, oo + k, &a);
    }
  }
  return Sum(a);
}

// The int16 kernels by byte dot products, which take four products a lane, and of which most cores run two per cycle
// where they run one int16 multiply-add. A multiplier is split into its bytes, a = 256 h + l with h signed and l
// unsigned, and the two sums give the same integer. Of 2^18 dimensions no lane comes near its limit.
constexpr size_t kMaxDotprodDims = size_t(1) << 18;

struct SplitInt16 {
  int8x16_t h;
  uint8x16_t l;
};

inline SplitInt16 LoadSplit(const int16_t* a) {
  const uint8x16_t a0 = vreinterpretq_u8_s16(vld1q_s16(a)), a1 = vreinterpretq_u8_s16(vld1q_s16(a + 8));
  return {vreinterpretq_s8_u8(vuzp2q_u8(a0, a1)), vuzp1q_u8(a0, a1)};
}

inline float SumSplit(int64_t h, uint64_t l) { return static_cast<float>(256 * h + static_cast<int64_t>(l)); }

// 8-bit codes do not fit the signed side of a dot product: it takes c - 128, and 128 sum_j h_j is added back.
TENANN_ARM_DOTPROD float DotI16Dotprod(const uint8_t* c, const int16_t* a, size_t d) {
  int32x4_t sh = vdupq_n_s32(0), h_sum = sh;
  uint32x4_t sl = vdupq_n_u32(0);
  for (size_t i = 0; i < d; i += 16) {
    const SplitInt16 s = LoadSplit(a + i);
    const uint8x16_t b = vld1q_u8(c + i);
    sh = vdotq_s32(sh, vreinterpretq_s8_u8(veorq_u8(b, vdupq_n_u8(0x80))), s.h);
    sl = vdotq_u32(sl, b, s.l);
    h_sum = vdotq_s32(h_sum, s.h, vdupq_n_s8(1));
  }
  return SumSplit(vaddlvq_s32(sh) + 128 * vaddlvq_s32(h_sum), vaddlvq_u32(sl));
}

TENANN_ARM_DOTPROD void DotI16X4Dotprod(const uint8_t* const* c, const int16_t* a, size_t d, float* out) {
  int32x4_t sh[4], h_sum = vdupq_n_s32(0);
  uint32x4_t sl[4];
  for (int k = 0; k < 4; ++k) sh[k] = vdupq_n_s32(0), sl[k] = vdupq_n_u32(0);
  for (size_t i = 0; i < d; i += 16) {
    const SplitInt16 s = LoadSplit(a + i);
    for (int k = 0; k < 4; ++k) {
      const uint8x16_t b = vld1q_u8(c[k] + i);
      sh[k] = vdotq_s32(sh[k], vreinterpretq_s8_u8(veorq_u8(b, vdupq_n_u8(0x80))), s.h);
      sl[k] = vdotq_u32(sl[k], b, s.l);
    }
    h_sum = vdotq_s32(h_sum, s.h, vdupq_n_s8(1));
  }
  const int64_t offset = 128 * vaddlvq_s32(h_sum);
  for (int k = 0; k < 4; ++k) out[k] = SumSplit(vaddlvq_s32(sh[k]) + offset, vaddlvq_u32(sl[k]));
}

TENANN_ARM_DOTPROD inline void AddNibbleProducts(uint8x16_t b, const SplitInt16& s, int32x4_t* sh, uint32x4_t* sl) {
  *sh = vdotq_s32(*sh, vreinterpretq_s8_u8(b), s.h);
  *sl = vdotq_u32(*sl, b, s.l);
}

TENANN_ARM_DOTPROD float Dot4bitDotprod(const uint8_t* c, const int16_t* ae, const int16_t* ao, size_t half) {
  int32x4_t sh0 = vdupq_n_s32(0), sh1 = sh0;
  uint32x4_t sl0 = vdupq_n_u32(0), sl1 = sl0;
  for (size_t k = 0; k < half; k += 16) {
    const uint8x16_t b = vld1q_u8(c + k);
    AddNibbleProducts(LowNibbles(b), LoadSplit(ae + k), &sh0, &sl0);
    AddNibbleProducts(HighNibbles(b), LoadSplit(ao + k), &sh1, &sl1);
  }
  return SumSplit(vaddlvq_s32(sh0) + vaddlvq_s32(sh1), vaddlvq_u32(sl0) + vaddlvq_u32(sl1));
}

TENANN_ARM_DOTPROD void Dot4bitX4Dotprod(const uint8_t* const* c, const int16_t* ae, const int16_t* ao, size_t half,
                                         float* out) {
  int32x4_t sh[4];
  uint32x4_t sl[4];
  for (int i = 0; i < 4; ++i) sh[i] = vdupq_n_s32(0), sl[i] = vdupq_n_u32(0);
  for (size_t k = 0; k < half; k += 16) {
    const SplitInt16 e = LoadSplit(ae + k), o = LoadSplit(ao + k);
    for (int i = 0; i < 4; ++i) {
      const uint8x16_t b = vld1q_u8(c[i] + k);
      AddNibbleProducts(LowNibbles(b), e, &sh[i], &sl[i]);
      AddNibbleProducts(HighNibbles(b), o, &sh[i], &sl[i]);
    }
  }
  for (int i = 0; i < 4; ++i) out[i] = SumSplit(vaddlvq_s32(sh[i]), vaddlvq_u32(sl[i]));
}

constexpr FoldKernels kNeon = {"NEON",     DotNeon,      DotX4Neon,
                               L2Neon,     L2X4Neon,     L2SymNeon,
                               IPSymNeon,  DotI16Neon,   DotI16X4Neon,
                               Dot4bitNeon, Dot4bitX4Neon, Norm4bitNeon, Sym4bitNeon};
constexpr FoldKernels kDotprod = {"NEON dot product", DotNeon, DotX4Neon, L2Neon, L2X4Neon, L2SymNeon, IPSymNeon,
                                  DotI16Dotprod, DotI16X4Dotprod, Dot4bitDotprod, Dot4bitX4Dotprod, Norm4bitNeon,
                                  Sym4bitNeon};

}  // namespace

const FoldKernels* PickFoldKernels(int /*bits*/, size_t d) {
  return CpuHasDotprod() && d <= kMaxDotprodDims ? &kDotprod : &kNeon;
}

const FoldKernels* FoldKernelsOf(const char* level) {
  if (strcmp(level, "dotprod") == 0) return CpuHasDotprod() ? &kDotprod : nullptr;
  if (strcmp(level, "neon") == 0) return &kNeon;
  return nullptr;
}

}  // namespace tenann

#endif  // __aarch64__
