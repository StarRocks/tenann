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

// The PiPNN kernels with AVX2 only. vpmaddubsw saturates at 16 bits, so codes are 7 bits (-63..63):
// one side of a dot product is taken as q + 64 (1..127) and four products add up in 16 bits (4 *
// 127 * 63 = 32004) before they are widened.

#include "tenann/index/internal/pipnn/int8_rows.h"

#if defined(__x86_64__)

#include <immintrin.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <numeric>

#define PIPNN_AVX2 __attribute__((target("avx2,fma")))

namespace tenann {
namespace pipnn {
namespace {

constexpr size_t kNr = 16;  // panel rows: two vectors of 8
constexpr int kMr = 4;      // rows against a panel at once
constexpr int32_t kFar = INT32_MAX;

size_t Stride(size_t d) { return (d + 31) / 32 * 32; }

PIPNN_AVX2 inline __m256i Load(const void* p) {
  return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}
inline size_t Pairs(const Rows8& r) {
  return (r.d + 7) / 8;
}  // 8 dimensions of a row: two groups of 4

PIPNN_AVX2 inline int32_t Sum(__m256i v) {
  const __m128i h = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  const __m128i t = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4e));
  return _mm_cvtsi128_si32(_mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1)));
}

PIPNN_AVX2 bool EncodeRow(const float* x, const float* center, size_t d, size_t stride, float mid,
                          float scale, int8_t* code, int32_t* norm, int32_t* sum) {
  const __m256 sc = _mm256_set1_ps(scale), md = _mm256_set1_ps(mid);
  const __m256 lo = _mm256_set1_ps(-63.f), hi = _mm256_set1_ps(63.f);
  const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  alignas(32) float tail[32], tail_center[32];
  __m256i nn = _mm256_setzero_si256(), ss = nn;
  int bad = 0;
  for (size_t j = 0; j < stride; j += 32) {
    const float* src = x + j;
    const float* ctr = center + j;
    if (j + 32 > d) {  // the padding encodes as 0
      for (size_t t = 0; t < 32; t++) {
        tail[t] = j + t < d ? x[j + t] : mid;
        tail_center[t] = j + t < d ? center[j + t] : 0.f;
      }
      src = tail;
      ctr = tail_center;
    }
    __m256i w[4];
    for (int t = 0; t < 4; t++) {
      const __m256 v = _mm256_loadu_ps(src + t * 8);
      bad |=
          _mm256_movemask_ps(_mm256_cmp_ps(_mm256_sub_ps(v, v), _mm256_setzero_ps(), _CMP_NEQ_UQ));
      // Clipped as floats: the conversion turns a value beyond int32 into INT32_MIN, the wrong end
      // for a large one.
      const __m256 centered = _mm256_sub_ps(v, _mm256_loadu_ps(ctr + t * 8));
      w[t] = _mm256_cvtps_epi32(
          _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(centered, md), sc), lo), hi));
    }
    const __m256i packed =
        _mm256_packs_epi16(_mm256_packs_epi32(w[0], w[1]), _mm256_packs_epi32(w[2], w[3]));
    const __m256i q = _mm256_permutevar8x32_epi32(packed, order);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(code + j), q);
    for (int half = 0; half < 2; half++) {
      const __m256i s =
          _mm256_cvtepi8_epi16(half ? _mm256_extracti128_si256(q, 1) : _mm256_castsi256_si128(q));
      nn = _mm256_add_epi32(nn, _mm256_madd_epi16(s, s));
      ss = _mm256_add_epi32(ss, _mm256_madd_epi16(s, _mm256_set1_epi16(1)));
    }
  }
  *sum = Sum(ss);
  *norm = Sum(nn);
  return bad == 0;
}

// Up to 16 rows (signed), 128 bytes per 8 dimensions: rows 0-7 and 8-15 dims 0-3, then the same
// rows dims 4-7.
PIPNN_AVX2 void PackPanel(const int8_t* const* rows, size_t m, size_t P, int8_t* out) {
  for (size_t v = 0; v < 2; v++) {
    for (size_t p = 0; p < P; p += 4) {  // 32 bytes of each row; rows are padded to 32
      __m256i r[8], t[8];
      for (size_t i = 0; i < 8; i++)
        r[i] = v * 8 + i < m ? Load(rows[v * 8 + i] + p * 8) : _mm256_setzero_si256();
      for (int i = 0; i < 8; i += 2) {
        t[i] = _mm256_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm256_unpackhi_epi32(r[i], r[i + 1]);
      }
      for (int i = 0; i < 8; i += 4) {
        r[i] = _mm256_unpacklo_epi64(t[i], t[i + 2]);
        r[i + 1] = _mm256_unpackhi_epi64(t[i], t[i + 2]);
        r[i + 2] = _mm256_unpacklo_epi64(t[i + 1], t[i + 3]);
        r[i + 3] = _mm256_unpackhi_epi64(t[i + 1], t[i + 3]);
      }
      for (int i = 0; i < 4; i++) {
        t[i] = _mm256_permute2x128_si256(r[i], r[i + 4], 0x20);
        t[i + 4] = _mm256_permute2x128_si256(r[i], r[i + 4], 0x31);
      }
      for (size_t g = 0; g < 8 && p + g / 2 < P; g++) {
        _mm256_store_si256(
            reinterpret_cast<__m256i*>(out + (p + g / 2) * 128 + (g % 2) * 64 + v * 32), t[g]);
      }
    }
  }
}

// acc[r][v] = dot of row r (unsigned) with the panel rows (signed).
template <int MR>
PIPNN_AVX2 void Tile(const uint8_t* a, size_t stride, const int8_t* panel, size_t P,
                     __m256i acc[kMr][2]) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i s[MR][2];
#pragma GCC unroll 4
  for (int r = 0; r < MR; r++) s[r][0] = s[r][1] = _mm256_setzero_si256();
  for (size_t p = 0; p < P; p++) {
    const __m256i* b = reinterpret_cast<const __m256i*>(panel + p * 128);
#pragma GCC unroll 4
    for (int r = 0; r < MR; r++) {
      int32_t w0, w1;
      memcpy(&w0, a + r * stride + p * 8, 4);
      memcpy(&w1, a + r * stride + p * 8 + 4, 4);
      const __m256i q0 = _mm256_set1_epi32(w0), q1 = _mm256_set1_epi32(w1);
      const __m256i t0 =
          _mm256_add_epi16(_mm256_maddubs_epi16(q0, b[0]), _mm256_maddubs_epi16(q1, b[2]));
      const __m256i t1 =
          _mm256_add_epi16(_mm256_maddubs_epi16(q0, b[1]), _mm256_maddubs_epi16(q1, b[3]));
      s[r][0] = _mm256_add_epi32(s[r][0], _mm256_madd_epi16(t0, ones));
      s[r][1] = _mm256_add_epi32(s[r][1], _mm256_madd_epi16(t1, ones));
    }
  }
#pragma GCC unroll 4
  for (int r = 0; r < MR; r++) {
    acc[r][0] = s[r][0];
    acc[r][1] = s[r][1];
  }
}

PIPNN_AVX2 void TileN(int mr, const uint8_t* a, size_t stride, const int8_t* panel, size_t P,
                      __m256i acc[kMr][2]) {
  switch (mr) {
    case 4:
      return Tile<4>(a, stride, panel, P, acc);
    case 3:
      return Tile<3>(a, stride, panel, P, acc);
    case 2:
      return Tile<2>(a, stride, panel, P, acc);
    default:
      return Tile<1>(a, stride, panel, P, acc);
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

PIPNN_AVX2 inline uint32_t LessMask(__m256i a, __m256i b) {  // lanes with a < b
  return uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(b, a))));
}

// Row as q + 64, for the unsigned side.
PIPNN_AVX2 inline void Unsign(const int8_t* q, size_t bytes, uint8_t* out) {
  const __m256i c = _mm256_set1_epi8(64);
  for (size_t j = 0; j < bytes; j += 32) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j), _mm256_add_epi8(Load(q + j), c));
  }
}

// Each panel of 16 rows meets the rows from its first one on, so a pair is computed once and
// offered to both ends.
PIPNN_AVX2 void BlockKnn(const Rows8& r, const int32_t* ids, size_t s, int k, Scratch* sc,
                         int32_t* nn_idx, int32_t* nn_dist) {
  const size_t P = Pairs(r);
  int8_t* panel = sc->panel.Get<int8_t>(P * 128);
  uint8_t* u = sc->unsigned_rows.Get<uint8_t>(s * r.stride);  // the block's rows together, unsigned
  sc->rows.resize(s);
  sc->thr.assign(s + kNr, kFar);
  sc->corr.assign(s + kNr, 0);
  sc->norm.resize(s);
  const int8_t** rows = sc->rows.data();
  int32_t *thr = sc->thr.data(), *corr = sc->corr.data(), *norm = sc->norm.data();
  for (size_t i = 0; i < s; i++) {
    rows[i] = r.row(ids[i]);
    if (i + 4 < s) _mm_prefetch(reinterpret_cast<const char*>(r.row(ids[i + 4])), _MM_HINT_T0);
    Unsign(rows[i], r.stride, u + i * r.stride);
    norm[i] = r.pair_terms()[ids[i]];
    corr[i] = norm[i] + 128 * r.sum[ids[i]];  // dot(row i + 64, panel j) = xi.xj + 64 sum(xj)
  }
  std::fill(nn_idx, nn_idx + s * k, -1);
  std::fill(nn_dist, nn_dist + s * k, kFar);
  __m256i acc[kMr][2];
  alignas(32) int32_t dist[kNr];
  for (size_t j0 = 0; j0 < s; j0 += kNr) {
    const size_t m = std::min(kNr, s - j0);
    PackPanel(&rows[j0], m, P, panel);
    const uint32_t valid = (1u << m) - 1;
    const __m256i c0 = Load(corr + j0), c1 = Load(corr + j0 + 8);
    for (size_t i = j0; i < s; i += kMr) {
      const int mr = int(std::min<size_t>(kMr, s - i));
      TileN(mr, u + i * r.stride, r.stride, panel, P, acc);
      for (int t = 0; t < mr; t++) {
        const size_t ii = i + t;
        const __m256i ni = _mm256_set1_epi32(norm[ii]);
        const __m256i d0 =
            _mm256_sub_epi32(_mm256_add_epi32(ni, c0), _mm256_slli_epi32(acc[t][0], 1));
        const __m256i d1 =
            _mm256_sub_epi32(_mm256_add_epi32(ni, c1), _mm256_slli_epi32(acc[t][1], 1));
        const __m256i ti = _mm256_set1_epi32(thr[ii]);
        uint32_t hit = (LessMask(d0, ti) | LessMask(d1, ti) << 8) & valid;
        uint32_t col = 0;
        if (ii < j0 + m) {
          hit &= ~(1u << (ii - j0));
        } else {
          col = (LessMask(d0, Load(thr + j0)) | LessMask(d1, Load(thr + j0 + 8)) << 8) & valid;
        }
        if (!(hit | col)) continue;
        _mm256_store_si256(reinterpret_cast<__m256i*>(dist), d0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dist + 8), d1);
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

PIPNN_AVX2 void PackCenters(const Rows8& r, const int32_t* centers, size_t count, Centers8* out) {
  const size_t np = (count + kNr - 1) / kNr, psz = Pairs(r) * 128;
  out->count = count;
  int8_t* panels = out->panels.Get<int8_t>(np * psz);
  out->corr.assign(np * kNr, 0);
  const int8_t* rows[kNr];
  for (size_t p = 0; p < np; p++) {
    const size_t m = std::min(kNr, count - p * kNr);
    for (size_t i = 0; i < m; i++) {
      const int32_t id = centers[p * kNr + i];
      rows[i] = r.row(id);
      out->corr[p * kNr + i] = r.norm[id] + 128 * r.sum[id];
    }
    PackPanel(rows, m, Pairs(r), panels + p * psz);
  }
}

PIPNN_AVX2 void AssignCenters(const Rows8& r, const int32_t* ids, size_t S, const Centers8& c,
                              int f, Scratch* sc, uint16_t* out) {
  constexpr size_t kBatch = 128;
  const size_t P = Pairs(r), np = (c.count + kNr - 1) / kNr, psz = P * 128;
  const int8_t* panels = c.panels.data<int8_t>();
  uint8_t* u = sc->unsigned_rows.Get<uint8_t>(kBatch * r.stride);
  sc->top_dist.resize(kBatch * f);
  sc->top_idx.resize(kBatch * f);
  int32_t *D = sc->top_dist.data(), *I = sc->top_idx.data();
  __m256i acc[kMr][2];
  alignas(32) int32_t dist[kNr];
  for (size_t b0 = 0; b0 < S; b0 += kBatch) {
    const size_t nb = std::min(kBatch, S - b0);
    for (size_t i = 0; i < nb; i++) {
      if (b0 + i + 4 < S)
        _mm_prefetch(reinterpret_cast<const char*>(r.row(ids[b0 + i + 4])), _MM_HINT_T0);
      Unsign(r.row(ids[b0 + i]), r.stride, u + i * r.stride);
    }
    std::fill(D, D + kBatch * f, kFar);
    std::fill(I, I + kBatch * f, 0);
    for (size_t p = 0; p < np; p++) {
      const uint32_t valid = (1u << std::min(kNr, c.count - p * kNr)) - 1;
      const __m256i c0 = Load(c.corr.data() + p * kNr), c1 = Load(c.corr.data() + p * kNr + 8);
      for (size_t i = 0; i < nb; i += kMr) {
        const int mr = int(std::min<size_t>(kMr, nb - i));
        TileN(mr, u + i * r.stride, r.stride, panels + p * psz, P, acc);
        for (int t = 0; t < mr; t++) {
          int32_t *Dt = D + (i + t) * f, *It = I + (i + t) * f;
          const __m256i ti = _mm256_set1_epi32(Dt[f - 1]);
          const __m256i d0 = _mm256_sub_epi32(c0, _mm256_slli_epi32(acc[t][0], 1));
          const __m256i d1 = _mm256_sub_epi32(c1, _mm256_slli_epi32(acc[t][1], 1));
          uint32_t hit = (LessMask(d0, ti) | LessMask(d1, ti) << 8) & valid;
          if (!hit) continue;
          _mm256_store_si256(reinterpret_cast<__m256i*>(dist), d0);
          _mm256_store_si256(reinterpret_cast<__m256i*>(dist + 8), d1);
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

// Distances of row a, given as q + 64, to M <= 4 rows.
template <int M>
PIPNN_AVX2 inline void DistM(const Rows8& r, int32_t a, const uint8_t* ua, const int32_t* b,
                             int32_t* dis) {
  const __m256i ones = _mm256_set1_epi16(1);
  __m256i s[M];
#pragma GCC unroll 4
  for (int t = 0; t < M; t++) s[t] = _mm256_setzero_si256();
  size_t j = 0;
  for (; j + 64 <= r.stride; j += 64) {
    const __m256i u0 = Load(ua + j), u1 = Load(ua + j + 32);
#pragma GCC unroll 4
    for (int t = 0; t < M; t++) {
      const int8_t* q = r.row(b[t]) + j;
      const __m256i pairs = _mm256_add_epi16(_mm256_maddubs_epi16(u0, Load(q)),
                                             _mm256_maddubs_epi16(u1, Load(q + 32)));
      s[t] = _mm256_add_epi32(s[t], _mm256_madd_epi16(pairs, ones));
    }
  }
  if (j < r.stride) {
    const __m256i u0 = Load(ua + j);
#pragma GCC unroll 4
    for (int t = 0; t < M; t++) {
      s[t] = _mm256_add_epi32(
          s[t], _mm256_madd_epi16(_mm256_maddubs_epi16(u0, Load(r.row(b[t]) + j)), ones));
    }
  }
  const int32_t* term = r.pair_terms();
  for (int t = 0; t < M; t++) dis[t] = term[a] + term[b[t]] + 128 * r.sum[b[t]] - 2 * Sum(s[t]);
}

PIPNN_AVX2 void Distances(const Rows8& r, int32_t a, const int32_t* b, size_t count, Scratch* sc,
                          int32_t* dis) {
  uint8_t* u = sc->unsigned_rows.Get<uint8_t>(r.stride);
  Unsign(r.row(a), r.stride, u);
  for (size_t t = 4; t < std::min<size_t>(8, count); t++) {
    _mm_prefetch(reinterpret_cast<const char*>(r.row(b[t])), _MM_HINT_T0);
  }
  size_t j = 0;
  for (; j + 4 <= count; j += 4) {
    for (size_t t = j + 8; t < std::min(j + 12, count); t++) {
      _mm_prefetch(reinterpret_cast<const char*>(r.row(b[t])), _MM_HINT_T0);
    }
    DistM<4>(r, a, u, b + j, dis + j);
  }
  for (; j < count; j++) DistM<1>(r, a, u, b + j, dis + j);
}

// The distances are compared as floats, as HNSW compares the float distances its storage returns.
PIPNN_AVX2 void Prune(const Rows8& r, int32_t x, const int32_t* cand, size_t l, int R, Scratch* sc,
                      int32_t* out) {
  sc->dx.resize(l);
  sc->order.resize(l);
  sc->selected.resize(l);
  int32_t *dx = sc->dx.data(), *sel = sc->selected.data();
  int* order = sc->order.data();
  uint8_t* u = sc->unsigned_rows.Get<uint8_t>(r.stride);
  Unsign(r.row(x), r.stride, u);
  size_t j = 0;
  for (; j + 4 <= l; j += 4) {
    for (size_t t = j + 4; t < std::min(j + 8, l); t++) {
      _mm_prefetch(reinterpret_cast<const char*>(r.row(cand[t])), _MM_HINT_T0);
    }
    DistM<4>(r, x, u, cand + j, dx + j);
  }
  for (; j < l; j++) DistM<1>(r, x, u, cand + j, dx + j);
  std::iota(order, order + l, 0);
  std::sort(order, order + l,
            [&](int a, int b) { return dx[a] < dx[b] || (dx[a] == dx[b] && cand[a] < cand[b]); });
  int na = 0;
  for (size_t t = 0; t < l && na < R; t++) {
    const int c = order[t];
    const float dxc = float(dx[c]);
    bool kept = true;
    Unsign(r.row(cand[c]), r.stride, u);
    int y = 0;
    for (; kept && y + 4 <= na; y += 4) {
      int32_t dyc[4];
      DistM<4>(r, cand[c], u, sel + y, dyc);
      kept = !(float(dyc[0]) < dxc || float(dyc[1]) < dxc || float(dyc[2]) < dxc ||
               float(dyc[3]) < dxc);
    }
    for (; kept && y < na; y++) {
      int32_t dyc;
      DistM<1>(r, cand[c], u, sel + y, &dyc);
      kept = !(float(dyc) < dxc);
    }
    if (kept) sel[na++] = cand[c];
  }
  std::copy(sel, sel + na, out);
  std::fill(out + na, out + R, -1);
}

// Index of the first of v[0..n) equal to x, or -1.
PIPNN_AVX2 inline int Find16(const uint16_t* v, int n, uint16_t x) {
  const __m256i hv = _mm256_set1_epi16(short(x));
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    const uint32_t eq = uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi16(hv, Load(v + i))));
    if (eq) return i + __builtin_ctz(eq) / 2;
  }
  for (; i < n; i++) {
    if (v[i] == x) return i;
  }
  return -1;
}

inline bool Less(uint16_t ka, int32_t ia, uint16_t kb, int32_t ib) {
  return ka < kb || (ka == kb && ia < ib);
}

PIPNN_AVX2 inline void OfferImpl(const Pool8& r, int32_t cand, uint16_t h, uint16_t k) {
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
    __m256i mx = _mm256_setzero_si256();
    for (; i + 16 <= n; i += 16) mx = _mm256_max_epu16(mx, Load(key + i));
    alignas(32) uint16_t t[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(t), mx);
    top = *std::max_element(t, t + 16);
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

PIPNN_AVX2 void Offer(const Pool8& pool, int32_t cand, uint16_t bucket, uint16_t key) {
  OfferImpl(pool, cand, bucket, key);
}

// The bucket of candidate `other` in the pool of the row whose sketch is (p0, p1).
PIPNN_AVX2 inline uint16_t Bucket(const float* sk, __m256 p0, __m256 p1, int32_t other,
                                  unsigned mask) {
  const float* o = sk + size_t(other) * 16;
  const __m256 zero = _mm256_setzero_ps();
  const unsigned lo = unsigned(
      _mm256_movemask_ps(_mm256_cmp_ps(_mm256_sub_ps(_mm256_loadu_ps(o), p0), zero, _CMP_GE_OQ)));
  const unsigned hi = unsigned(_mm256_movemask_ps(
      _mm256_cmp_ps(_mm256_sub_ps(_mm256_loadu_ps(o + 8), p1), zero, _CMP_GE_OQ)));
  return uint16_t((lo | hi << 8) & mask);
}

PIPNN_AVX2 void OfferBlock(const int32_t* ids, size_t s, int k, const int32_t* nn_idx,
                           const uint16_t* nn_key, const uint16_t* nn_rev_key, const float* sketch,
                           unsigned bucket_mask, const PoolTable& table, Scratch* sc) {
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
    if (i + 8 < s)
      _mm_prefetch(reinterpret_cast<const char*>(sketch + size_t(ids[i + 8]) * 16), _MM_HINT_T0);
    memcpy(sk + i * 16, sketch + size_t(ids[i]) * 16, 64);
  }
  for (size_t a = 0; a < s; a++) {
    if (a + 4 < s) {
      const Pool8 f = table.PoolOf(ids[a + 4]);
      for (int b = 0; b < f.capacity * 8; b += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(f.bucket) + b, _MM_HINT_T0);
      }
      _mm_prefetch(reinterpret_cast<const char*>(f.count), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(f.farthest), _MM_HINT_T0);
    }
    const Pool8 pool = table.PoolOf(ids[a]);
    std::atomic<uint8_t>* lock = table.LockOf(ids[a]);
    const __m256 p0 = _mm256_loadu_ps(sk + a * 16), p1 = _mm256_loadu_ps(sk + a * 16 + 8);
    while (lock->exchange(1, std::memory_order_acquire)) {
      while (lock->load(std::memory_order_relaxed)) _mm_pause();
    }
    for (size_t t = a * k; t < (a + 1) * k && nn_idx[t] >= 0; t++) {
      OfferImpl(pool, ids[nn_idx[t]], Bucket(sk, p0, p1, nn_idx[t], bucket_mask), nn_key[t]);
    }
    for (int32_t t = off[a]; t < off[a + 1]; t++) {
      OfferImpl(pool, ids[sc->rev_src[t]], Bucket(sk, p0, p1, sc->rev_src[t], bucket_mask),
                sc->rev_key[t]);
    }
    lock->store(0, std::memory_order_release);
  }
}

const Int8Kernels kKernels = {"avx2",   7,           Stride,        EncodeRow,
                              BlockKnn, PackCenters, AssignCenters, Distances,
                              Prune,    Offer,       OfferBlock,    internal::SketchRowAvx2};

}  // namespace

namespace internal {

// One row at a time, four pairs of accumulators: the summation order fixes the low bits of a
// sketch, and with them which candidates share a bucket.
PIPNN_AVX2 void SketchRowAvx2(const float* x, size_t d, const float* planes, float* out) {
  __m256 lo[4], hi[4];
  for (int u = 0; u < 4; u++) {
    lo[u] = _mm256_setzero_ps();
    hi[u] = _mm256_setzero_ps();
  }
  size_t j = 0;
  for (; j + 4 <= d; j += 4) {
    for (int u = 0; u < 4; u++) {
      const __m256 xj = _mm256_set1_ps(x[j + u]);
      const float* h = planes + (j + u) * 16;
      lo[u] = _mm256_fmadd_ps(xj, _mm256_loadu_ps(h), lo[u]);
      hi[u] = _mm256_fmadd_ps(xj, _mm256_loadu_ps(h + 8), hi[u]);
    }
  }
  for (; j < d; j++) {
    const __m256 xj = _mm256_set1_ps(x[j]);
    lo[0] = _mm256_fmadd_ps(xj, _mm256_loadu_ps(planes + j * 16), lo[0]);
    hi[0] = _mm256_fmadd_ps(xj, _mm256_loadu_ps(planes + j * 16 + 8), hi[0]);
  }
  _mm256_storeu_ps(out, _mm256_add_ps(_mm256_add_ps(lo[0], lo[1]), _mm256_add_ps(lo[2], lo[3])));
  _mm256_storeu_ps(out + 8,
                   _mm256_add_ps(_mm256_add_ps(hi[0], hi[1]), _mm256_add_ps(hi[2], hi[3])));
}

const Int8Kernels* Avx2Kernels() { return &kKernels; }

}  // namespace internal

}  // namespace pipnn
}  // namespace tenann

#endif  // __x86_64__
