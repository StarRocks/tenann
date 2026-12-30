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
//
// The candidate pool keeps faiss's HashPrune rules, the prune faiss's robust_prune rule and the
// sketch is faiss's AVX2 sketch_rows (faiss/impl/pipnn, faiss/impl/PiPNN.cpp):
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of the faiss source tree.

// The PiPNN kernels for arm64 with the byte dot products of Armv8.2 (sdot). It multiplies signed by
// signed and adds up in 32 bits: codes are 8 bits, and need no offset.

#include "tenann/index/internal/pipnn/int8_rows.h"

#if defined(__aarch64__)

#include <algorithm>
#include <climits>
#include <cstring>
#include <numeric>

#include "tenann/index/internal/arm_dotprod.h"

namespace tenann {
namespace pipnn {
namespace {

constexpr size_t kNr = 16;  // panel rows: four vectors of 4
constexpr int kNv = 4;
constexpr int kMr = 4;  // rows against a panel at once
constexpr int32_t kFar = INT32_MAX;

size_t Stride(size_t d) { return (d + 15) / 16 * 16; }

inline void Prefetch(const void* p) { __builtin_prefetch(p, 0, 3); }

// A bit per lane, given lanes of all ones or all zeros.
inline uint32_t MaskOf(const uint32x4_t m[4]) {
  const uint8x16_t bits = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
  const uint16x8_t lo = vuzp1q_u16(vreinterpretq_u16_u32(m[0]), vreinterpretq_u16_u32(m[1]));
  const uint16x8_t hi = vuzp1q_u16(vreinterpretq_u16_u32(m[2]), vreinterpretq_u16_u32(m[3]));
  uint8x16_t b = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(lo), vreinterpretq_u8_u16(hi)), bits);
  b = vpaddq_u8(b, b);
  b = vpaddq_u8(b, b);
  b = vpaddq_u8(b, b);
  return vgetq_lane_u16(vreinterpretq_u16_u8(b), 0);
}

bool EncodeRow(const float* x, const float* center, size_t d, size_t stride, float mid, float scale,
               int8_t* code, int32_t* norm, int32_t* sum) {
  const float32x4_t sc = vdupq_n_f32(scale), md = vdupq_n_f32(mid);
  const float32x4_t lo = vdupq_n_f32(-128.f), hi = vdupq_n_f32(127.f);
  float tail[16], tail_center[16];
  uint32x4_t good = vdupq_n_u32(~0u);
  int32x4_t nn = vdupq_n_s32(0), ss = nn;
  for (size_t j = 0; j < stride; j += 16) {
    const float* src = x + j;
    const float* ctr = center + j;
    if (j + 16 > d) {  // the padding encodes as 0
      for (size_t t = 0; t < 16; t++) {
        tail[t] = j + t < d ? x[j + t] : mid;
        tail_center[t] = j + t < d ? center[j + t] : 0.f;
      }
      src = tail;
      ctr = tail_center;
    }
    int32x4_t w[4];
    for (int t = 0; t < 4; t++) {
      const float32x4_t v = vld1q_f32(src + t * 4);
      good = vandq_u32(good, vceqzq_f32(vsubq_f32(v, v)));  // inf - inf and NaN are not 0
      const float32x4_t centered = vsubq_f32(v, vld1q_f32(ctr + t * 4));
      const float32x4_t f = vmulq_f32(vsubq_f32(centered, md), sc);
      w[t] = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(f, lo), hi));
    }
    const int16x8_t w0 = vcombine_s16(vmovn_s32(w[0]), vmovn_s32(w[1]));
    const int16x8_t w1 = vcombine_s16(vmovn_s32(w[2]), vmovn_s32(w[3]));
    vst1q_s8(code + j, vcombine_s8(vmovn_s16(w0), vmovn_s16(w1)));
    for (const int16x8_t s : {w0, w1}) {
      nn = vmlal_high_s16(vmlal_s16(nn, vget_low_s16(s), vget_low_s16(s)), s, s);
      ss = vpadalq_s16(ss, s);
    }
  }
  *sum = vaddvq_s32(ss);
  *norm = vaddvq_s32(nn);
  return vminvq_u32(good) != 0;
}

// Up to 16 rows, 64 bytes per 4 dimensions: 4 bytes of each row in turn; missing rows are 0.
void PackPanel(const int8_t* const* rows, size_t m, size_t stride, int8_t* out) {
  for (size_t v = 0; v < kNv; v++) {
    for (size_t p = 0; p < stride; p += 16) {
      int32x4_t r[4];
      for (size_t i = 0; i < 4; i++) {
        const size_t row = v * 4 + i;
        r[i] = row < m ? vreinterpretq_s32_s8(vld1q_s8(rows[row] + p)) : vdupq_n_s32(0);
      }
      const int64x2_t t0 = vreinterpretq_s64_s32(vtrn1q_s32(r[0], r[1]));
      const int64x2_t t1 = vreinterpretq_s64_s32(vtrn2q_s32(r[0], r[1]));
      const int64x2_t t2 = vreinterpretq_s64_s32(vtrn1q_s32(r[2], r[3]));
      const int64x2_t t3 = vreinterpretq_s64_s32(vtrn2q_s32(r[2], r[3]));
      int8_t* to = out + p * kNr + v * 16;
      vst1q_s8(to, vreinterpretq_s8_s64(vtrn1q_s64(t0, t2)));
      vst1q_s8(to + 64, vreinterpretq_s8_s64(vtrn1q_s64(t1, t3)));
      vst1q_s8(to + 128, vreinterpretq_s8_s64(vtrn2q_s64(t0, t2)));
      vst1q_s8(to + 192, vreinterpretq_s8_s64(vtrn2q_s64(t1, t3)));
    }
  }
}

// Adds the products of 4 dimensions, the G-th four of a: panel rows with MR rows.
template <int MR, int G>
TENANN_ARM_DOTPROD inline void TileStep(const int8x16_t a[MR], const int8_t* panel,
                                        int32x4_t s[MR][kNv]) {
#pragma GCC unroll 4
  for (int v = 0; v < kNv; v++) {
    const int8x16_t b = vld1q_s8(panel + G * 64 + v * 16);
#pragma GCC unroll 4
    for (int r = 0; r < MR; r++) s[r][v] = vdotq_laneq_s32(s[r][v], b, a[r], G);
  }
}

// acc[r][v] = dot of row r with the panel rows.
template <int MR>
TENANN_ARM_DOTPROD void Tile(const int8_t* a, size_t stride, const int8_t* panel,
                             int32x4_t acc[kMr][kNv]) {
  int32x4_t s[MR][kNv];
#pragma GCC unroll 4
  for (int r = 0; r < MR; r++) s[r][0] = s[r][1] = s[r][2] = s[r][3] = vdupq_n_s32(0);
  for (size_t p = 0; p < stride; p += 16) {
    int8x16_t q[MR];
#pragma GCC unroll 4
    for (int r = 0; r < MR; r++) q[r] = vld1q_s8(a + r * stride + p);
    TileStep<MR, 0>(q, panel + p * kNr, s);
    TileStep<MR, 1>(q, panel + p * kNr, s);
    TileStep<MR, 2>(q, panel + p * kNr, s);
    TileStep<MR, 3>(q, panel + p * kNr, s);
  }
#pragma GCC unroll 4
  for (int r = 0; r < MR; r++) {
#pragma GCC unroll 4
    for (int v = 0; v < kNv; v++) acc[r][v] = s[r][v];
  }
}

TENANN_ARM_DOTPROD void TileN(int mr, const int8_t* a, size_t stride, const int8_t* panel,
                              int32x4_t acc[kMr][kNv]) {
  switch (mr) {
    case 4:
      return Tile<4>(a, stride, panel, acc);
    case 3:
      return Tile<3>(a, stride, panel, acc);
    case 2:
      return Tile<2>(a, stride, panel, acc);
    default:
      return Tile<1>(a, stride, panel, acc);
  }
}

// Inserts into k slots sorted by distance if it beats the last one; an equal distance stays behind.
inline void Insert(int32_t* D, int32_t* I, int k, int32_t v, int32_t id) {
  if (v >= D[k - 1]) return;
  int p = k - 1;
  for (; p > 0 && v < D[p - 1]; p--) {
    D[p] = D[p - 1];
    I[p] = I[p - 1];
  }
  D[p] = v;
  I[p] = id;
}

// The distances of a row to 16 others, whose terms are at `terms`, less the row's own term; returns
// which are below the thresholds.
inline uint32_t DistancesBelow(const int32x4_t dot[kNv], const int32_t* terms, int32x4_t row_term,
                               int32x4_t threshold, int32x4_t dist[kNv]) {
  uint32x4_t less[kNv];
  for (int v = 0; v < kNv; v++) {
    dist[v] = vsubq_s32(vaddq_s32(row_term, vld1q_s32(terms + v * 4)), vshlq_n_s32(dot[v], 1));
    less[v] = vcltq_s32(dist[v], threshold);
  }
  return MaskOf(less);
}

// Each panel of 16 rows meets the rows from its first one on, so a pair is computed once and
// offered to both ends.
TENANN_ARM_DOTPROD void BlockKnn(const Rows8& r, const int32_t* ids, size_t s, int k, Scratch* sc,
                                 int32_t* nn_idx, int32_t* nn_dist) {
  int8_t* panel = sc->panel.Get<int8_t>(r.stride * kNr);
  int8_t* q = sc->unsigned_rows.Get<int8_t>(s * r.stride);  // the block's rows together
  sc->rows.resize(s);
  sc->thr.assign(s + kNr, kFar);
  sc->corr.assign(s + kNr, 0);
  const int8_t** rows = sc->rows.data();
  int32_t *thr = sc->thr.data(), *term = sc->corr.data();
  for (size_t i = 0; i < s; i++) {
    if (i + 4 < s) Prefetch(r.row(ids[i + 4]));
    rows[i] = q + i * r.stride;
    memcpy(q + i * r.stride, r.row(ids[i]), r.stride);
    term[i] = r.pair_terms()[ids[i]];
  }
  std::fill(nn_idx, nn_idx + s * k, -1);
  std::fill(nn_dist, nn_dist + s * k, kFar);
  int32x4_t acc[kMr][kNv], d[kNv];
  int32_t dist[kNr];
  for (size_t j0 = 0; j0 < s; j0 += kNr) {
    const size_t m = std::min(kNr, s - j0);
    PackPanel(&rows[j0], m, r.stride, panel);
    const uint32_t valid = (1u << m) - 1;
    for (size_t i = j0; i < s; i += kMr) {
      const int mr = int(std::min<size_t>(kMr, s - i));
      TileN(mr, rows[i], r.stride, panel, acc);
      for (int t = 0; t < mr; t++) {
        const size_t ii = i + t;
        uint32_t hit =
            DistancesBelow(acc[t], term + j0, vdupq_n_s32(term[ii]), vdupq_n_s32(thr[ii]), d) &
            valid;
        uint32_t col = 0;
        if (ii < j0 + m) {
          hit &= ~(1u << (ii - j0));
        } else {
          uint32x4_t less[kNv];
          for (int v = 0; v < kNv; v++) less[v] = vcltq_s32(d[v], vld1q_s32(thr + j0 + v * 4));
          col = MaskOf(less) & valid;
        }
        if (!(hit | col)) continue;
        for (int v = 0; v < kNv; v++) vst1q_s32(dist + v * 4, d[v]);
        if (hit) {
          int32_t *D = nn_dist + ii * k, *I = nn_idx + ii * k;
          for (; hit; hit &= hit - 1) {
            const int b = __builtin_ctz(hit);
            Insert(D, I, k, dist[b], int32_t(j0 + b));
          }
          thr[ii] = D[k - 1];
        }
        for (; col; col &= col - 1) {
          const int b = __builtin_ctz(col);
          const size_t j = j0 + b;
          Insert(nn_dist + j * k, nn_idx + j * k, k, dist[b], int32_t(ii));
          thr[j] = nn_dist[j * k + k - 1];
        }
      }
    }
  }
}

void PackCenters(const Rows8& r, const int32_t* centers, size_t count, Centers8* out) {
  const size_t np = (count + kNr - 1) / kNr, psz = r.stride * kNr;
  out->count = count;
  int8_t* panels = out->panels.Get<int8_t>(np * psz);
  out->corr.assign(np * kNr, 0);
  const int8_t* rows[kNr];
  for (size_t p = 0; p < np; p++) {
    const size_t m = std::min(kNr, count - p * kNr);
    for (size_t i = 0; i < m; i++) {
      const int32_t id = centers[p * kNr + i];
      rows[i] = r.row(id);
      out->corr[p * kNr + i] = r.norm[id];
    }
    PackPanel(rows, m, r.stride, panels + p * psz);
  }
}

TENANN_ARM_DOTPROD void AssignCenters(const Rows8& r, const int32_t* ids, size_t S,
                                      const Centers8& c, int f, Scratch* sc, uint16_t* out) {
  constexpr size_t kBatch = 128;
  const size_t np = (c.count + kNr - 1) / kNr, psz = r.stride * kNr;
  const int8_t* panels = c.panels.data<int8_t>();
  int8_t* q = sc->unsigned_rows.Get<int8_t>(kBatch * r.stride);
  sc->top_dist.resize(kBatch * f);
  sc->top_idx.resize(kBatch * f);
  int32_t *D = sc->top_dist.data(), *I = sc->top_idx.data();
  int32x4_t acc[kMr][kNv], d[kNv];
  int32_t dist[kNr];
  for (size_t b0 = 0; b0 < S; b0 += kBatch) {
    const size_t nb = std::min(kBatch, S - b0);
    for (size_t i = 0; i < nb; i++) {
      if (b0 + i + 4 < S) Prefetch(r.row(ids[b0 + i + 4]));
      memcpy(q + i * r.stride, r.row(ids[b0 + i]), r.stride);
    }
    std::fill(D, D + kBatch * f, kFar);
    std::fill(I, I + kBatch * f, 0);
    for (size_t p = 0; p < np; p++) {
      const uint32_t valid = (1u << std::min(kNr, c.count - p * kNr)) - 1;
      const int32_t* term = c.corr.data() + p * kNr;
      for (size_t i = 0; i < nb; i += kMr) {
        const int mr = int(std::min<size_t>(kMr, nb - i));
        TileN(mr, q + i * r.stride, r.stride, panels + p * psz, acc);
        for (int t = 0; t < mr; t++) {
          int32_t *Dt = D + (i + t) * f, *It = I + (i + t) * f;
          uint32_t hit =
              DistancesBelow(acc[t], term, vdupq_n_s32(0), vdupq_n_s32(Dt[f - 1]), d) & valid;
          if (!hit) continue;
          for (int v = 0; v < kNv; v++) vst1q_s32(dist + v * 4, d[v]);
          for (; hit; hit &= hit - 1) {
            const int b = __builtin_ctz(hit);
            Insert(Dt, It, f, dist[b], int32_t(p * kNr + b));
          }
        }
      }
    }
    for (size_t i = 0; i < nb * f; i++) out[b0 * f + i] = uint16_t(I[i]);
  }
}

// Distances of row a to M <= 4 rows.
template <int M>
TENANN_ARM_DOTPROD inline void DistM(const Rows8& r, int32_t a, const int32_t* b, int32_t* dis) {
  const int8_t* qa = r.row(a);
  int32x4_t s[M][2];
#pragma GCC unroll 4
  for (int t = 0; t < M; t++) s[t][0] = s[t][1] = vdupq_n_s32(0);
  size_t j = 0;
  for (; j + 32 <= r.stride; j += 32) {
    const int8x16_t a0 = vld1q_s8(qa + j), a1 = vld1q_s8(qa + j + 16);
#pragma GCC unroll 4
    for (int t = 0; t < M; t++) {
      const int8_t* q = r.row(b[t]) + j;
      s[t][0] = vdotq_s32(s[t][0], a0, vld1q_s8(q));
      s[t][1] = vdotq_s32(s[t][1], a1, vld1q_s8(q + 16));
    }
  }
  if (j < r.stride) {
    const int8x16_t a0 = vld1q_s8(qa + j);
#pragma GCC unroll 4
    for (int t = 0; t < M; t++) s[t][0] = vdotq_s32(s[t][0], a0, vld1q_s8(r.row(b[t]) + j));
  }
  const int32_t* term = r.pair_terms();
  for (int t = 0; t < M; t++) {
    dis[t] = term[a] + term[b[t]] - 2 * vaddvq_s32(vaddq_s32(s[t][0], s[t][1]));
  }
}

TENANN_ARM_DOTPROD void Distances(const Rows8& r, int32_t a, const int32_t* b, size_t count,
                                  Scratch* /*sc*/, int32_t* dis) {
  for (size_t t = 4; t < std::min<size_t>(8, count); t++) Prefetch(r.row(b[t]));
  size_t j = 0;
  for (; j + 4 <= count; j += 4) {
    for (size_t t = j + 8; t < std::min(j + 12, count); t++) Prefetch(r.row(b[t]));
    DistM<4>(r, a, b + j, dis + j);
  }
  for (; j < count; j++) DistM<1>(r, a, b + j, dis + j);
}

// The distances are compared as floats, as HNSW compares the float distances its storage returns.
TENANN_ARM_DOTPROD void Prune(const Rows8& r, int32_t x, const int32_t* cand, size_t l, int R,
                              Scratch* sc, int32_t* out) {
  sc->dx.resize(l);
  sc->order.resize(l);
  sc->selected.resize(l);
  int32_t *dx = sc->dx.data(), *sel = sc->selected.data();
  int* order = sc->order.data();
  size_t j = 0;
  for (; j + 4 <= l; j += 4) {
    for (size_t t = j + 4; t < std::min(j + 8, l); t++) Prefetch(r.row(cand[t]));
    DistM<4>(r, x, cand + j, dx + j);
  }
  for (; j < l; j++) DistM<1>(r, x, cand + j, dx + j);
  std::iota(order, order + l, 0);
  std::sort(order, order + l,
            [&](int a, int b) { return dx[a] < dx[b] || (dx[a] == dx[b] && cand[a] < cand[b]); });
  int na = 0;
  for (size_t t = 0; t < l && na < R; t++) {
    const int c = order[t];
    const float dxc = float(dx[c]);
    bool kept = true;
    int y = 0;
    for (; kept && y + 4 <= na; y += 4) {
      int32_t dyc[4];
      DistM<4>(r, cand[c], sel + y, dyc);
      kept = !(float(dyc[0]) < dxc || float(dyc[1]) < dxc || float(dyc[2]) < dxc ||
               float(dyc[3]) < dxc);
    }
    for (; kept && y < na; y++) {
      int32_t dyc;
      DistM<1>(r, cand[c], sel + y, &dyc);
      kept = !(float(dyc) < dxc);
    }
    if (kept) sel[na++] = cand[c];
  }
  std::copy(sel, sel + na, out);
  std::fill(out + na, out + R, -1);
}

// Index of the first of v[0..n) equal to x, or -1.
inline int Find16(const uint16_t* v, int n, uint16_t x) {
  const uint16x8_t hv = vdupq_n_u16(x);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const uint8x16_t eq = vuzp1q_u8(vreinterpretq_u8_u16(vceqq_u16(hv, vld1q_u16(v + i))),
                                    vreinterpretq_u8_u16(vceqq_u16(hv, vld1q_u16(v + i + 8))));
    // 4 bits per value
    const uint64_t bits =
        vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(vreinterpretq_u16_u8(eq), 4)), 0);
    if (bits) return i + __builtin_ctzll(bits) / 4;
  }
  for (; i < n; i++) {
    if (v[i] == x) return i;
  }
  return -1;
}

inline bool Less(uint16_t ka, int32_t ia, uint16_t kb, int32_t ib) {
  return ka < kb || (ka == kb && ia < ib);
}

inline void OfferImpl(const Pool8& r, int32_t cand, uint16_t h, uint16_t k) {
  uint16_t *bucket = r.bucket, *key = r.key;
  int32_t* id = r.id;
  const int n = *r.count;
  // A full pool takes nothing that is not below its largest.
  if (n == r.capacity && *r.farthest != kNoFarthest &&
      !Less(k, cand, key[*r.farthest], id[*r.farthest]))
    return;
  int z = Find16(bucket, n, h);
  if (z >= 0) {
    // Its bucket is taken: the smaller of the two stays.
    if (!Less(k, cand, key[z], id[z])) return;
    id[z] = cand;
    key[z] = k;
    if (*r.farthest == z) *r.farthest = kNoFarthest;
    return;
  }
  if (n < r.capacity) {
    bucket[n] = h;
    key[n] = k;
    id[n] = cand;
    *r.count = uint8_t(n + 1);
    *r.farthest = kNoFarthest;
    return;
  }
  // A new bucket in a full pool replaces the largest (key, id) if it is below it.
  z = *r.farthest;
  if (z == kNoFarthest) {
    uint16_t top = 0;
    int i = 0;
    uint16x8_t mx = vdupq_n_u16(0);
    for (; i + 8 <= n; i += 8) mx = vmaxq_u16(mx, vld1q_u16(key + i));
    top = vmaxvq_u16(mx);
    for (; i < n; i++) top = std::max(top, key[i]);
    z = -1;
    for (int c = Find16(key, n, top); c >= 0;) {
      if (z < 0 || id[c] > id[z]) z = c;
      const int next = Find16(key + c + 1, n - c - 1, top);
      c = next < 0 ? -1 : c + 1 + next;
    }
    *r.farthest = uint8_t(z);
  }
  if (!Less(k, cand, key[z], id[z])) return;
  bucket[z] = h;
  key[z] = k;
  id[z] = cand;
  *r.farthest = kNoFarthest;
}

void Offer(const Pool8& pool, int32_t cand, uint16_t bucket, uint16_t key) {
  OfferImpl(pool, cand, bucket, key);
}

// The bucket of candidate `other` in the pool of the row whose sketch is p.
inline uint16_t Bucket(const float* sk, const float32x4x4_t& p, int32_t other, unsigned mask) {
  const float* o = sk + size_t(other) * 16;
  uint32x4_t ge[4];
  for (int v = 0; v < 4; v++) ge[v] = vcgezq_f32(vsubq_f32(vld1q_f32(o + v * 4), p.val[v]));
  return uint16_t(MaskOf(ge) & mask);
}

void OfferBlock(const int32_t* ids, size_t s, int k, const int32_t* nn_idx, const uint16_t* nn_key,
                const uint16_t* nn_rev_key, const float* sketch, unsigned bucket_mask,
                const PoolTable& table, Scratch* sc) {
  // Reverse links grouped by target.
  const size_t m = s * k;
  sc->rev_off.assign(s + 2, 0);
  int32_t* off = sc->rev_off.data();
  for (size_t t = 0; t < m; t++) {
    if (nn_idx[t] >= 0) off[nn_idx[t] + 2]++;
  }
  for (size_t i = 0; i < s; i++) off[i + 2] += off[i + 1];
  sc->rev_src.resize(m);
  sc->rev_key.resize(m);
  for (size_t i = 0; i < s; i++) {
    for (size_t t = i * k; t < (i + 1) * k && nn_idx[t] >= 0; t++) {
      const int32_t o = off[nn_idx[t] + 1]++;
      sc->rev_src[o] = int32_t(i);
      sc->rev_key[o] = nn_rev_key[t];
    }
  }
  sc->sketch.resize(s * 16);  // the block's sketches together: each is read about 2k times
  float* sk = sc->sketch.data();
  for (size_t i = 0; i < s; i++) {
    if (i + 8 < s) Prefetch(sketch + size_t(ids[i + 8]) * 16);
    memcpy(sk + i * 16, sketch + size_t(ids[i]) * 16, 64);
  }
  for (size_t a = 0; a < s; a++) {
    if (a + 4 < s) {
      const Pool8 f = table.PoolOf(ids[a + 4]);
      for (int b = 0; b < f.capacity * 8; b += 64) {
        Prefetch(reinterpret_cast<const char*>(f.bucket) + b);
      }
      Prefetch(f.count);
      Prefetch(f.farthest);
    }
    const Pool8 pool = table.PoolOf(ids[a]);
    std::atomic<uint8_t>* lock = table.LockOf(ids[a]);
    const float* pa = sk + a * 16;
    const float32x4x4_t p = {
        {vld1q_f32(pa), vld1q_f32(pa + 4), vld1q_f32(pa + 8), vld1q_f32(pa + 12)}};
    while (lock->exchange(1, std::memory_order_acquire)) {
      while (lock->load(std::memory_order_relaxed)) __asm__ __volatile__("isb");
    }
    for (size_t t = a * k; t < (a + 1) * k && nn_idx[t] >= 0; t++) {
      OfferImpl(pool, ids[nn_idx[t]], Bucket(sk, p, nn_idx[t], bucket_mask), nn_key[t]);
    }
    for (int32_t t = off[a]; t < off[a + 1]; t++) {
      OfferImpl(pool, ids[sc->rev_src[t]], Bucket(sk, p, sc->rev_src[t], bucket_mask),
                sc->rev_key[t]);
    }
    lock->store(0, std::memory_order_release);
  }
}

// The operations of SketchRowAvx2 in their order, so the same bits.
void SketchRow(const float* x, size_t d, const float* planes, float* out) {
  float32x4_t s[4][4];
  for (int u = 0; u < 4; u++) {
    for (int v = 0; v < 4; v++) s[u][v] = vdupq_n_f32(0);
  }
  size_t j = 0;
  for (; j + 4 <= d; j += 4) {
    for (int u = 0; u < 4; u++) {
      const float32x4_t xj = vdupq_n_f32(x[j + u]);
      for (int v = 0; v < 4; v++) {
        s[u][v] = vfmaq_f32(s[u][v], xj, vld1q_f32(planes + (j + u) * 16 + v * 4));
      }
    }
  }
  for (; j < d; j++) {
    const float32x4_t xj = vdupq_n_f32(x[j]);
    for (int v = 0; v < 4; v++) {
      s[0][v] = vfmaq_f32(s[0][v], xj, vld1q_f32(planes + j * 16 + v * 4));
    }
  }
  for (int v = 0; v < 4; v++) {
    vst1q_f32(out + v * 4, vaddq_f32(vaddq_f32(s[0][v], s[1][v]), vaddq_f32(s[2][v], s[3][v])));
  }
}

const Int8Kernels kKernels = {"dotprod",     8,         Stride, EncodeRow, BlockKnn,   PackCenters,
                              AssignCenters, Distances, Prune,  Offer,     OfferBlock, SketchRow};

}  // namespace

namespace internal {
const Int8Kernels* DotprodKernels() { return &kKernels; }
}  // namespace internal

}  // namespace pipnn
}  // namespace tenann

#endif  // __aarch64__
