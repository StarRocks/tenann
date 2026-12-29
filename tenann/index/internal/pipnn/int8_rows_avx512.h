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
// The candidate pool keeps faiss's HashPrune rules and the prune faiss's robust_prune rule
// (faiss/impl/pipnn, faiss/impl/PiPNN.cpp):
//
// Copyright (c) Meta Platforms, Inc. and affiliates.
//
// This source code is licensed under the MIT license found in the
// LICENSE file in the root directory of the faiss source tree.

// The PiPNN kernels with 512-bit vectors, for every AVX-512 instruction set. The multiply-adds of
// bytes take unsigned bytes by signed ones, so one side of every dot product is q + kOffset, and
// the kOffset * sum(q) that adds is taken off again. A file that includes this one first defines:
//   PIPNN_AVX512: the target attribute.
//   kMinCode, kMaxCode, kOffset: the code range, and what makes a code an unsigned byte.
//   Tail64(bytes): the mask of the first bytes of a vector.
//   AddDot(s, u, q): s plus the products of the bytes of u (unsigned) and q, by groups of 4.
//   Tile<MR>(a, panel, G, acc): acc[r][v] = the dots of row a[r] with the 16 rows in vector v of a
//     panel (unsigned, see PackPanel) of G groups.
//   RowDots<M>(a, b, stride, s): s[t] = the dot of row a (as unsigned) with row b[t], in 16 parts.

#pragma once

#include <immintrin.h>

#include <algorithm>
#include <climits>
#include <cstring>
#include <numeric>

#include "tenann/index/internal/pipnn/int8_rows.h"

namespace tenann {
namespace pipnn {
namespace {

constexpr size_t kNr = 48;  // panel rows: three vectors of 16
constexpr int kMr = 8;      // rows against a panel at once
constexpr int32_t kFar = INT32_MAX;

PIPNN_AVX512 bool EncodeRow(const float* x, const float* center, size_t d, size_t stride, float mid,
                            float scale, int8_t* code, int32_t* norm, int32_t* sum) {
  const __m512 sc = _mm512_set1_ps(scale), md = _mm512_set1_ps(mid);
  const __m512 lo = _mm512_set1_ps(float(kMinCode)), hi = _mm512_set1_ps(float(kMaxCode));
  __mmask16 bad = 0;
  for (size_t j = d; j < stride; j++) code[j] = 0;
  for (size_t j = 0; j < d; j += 16) {
    const __mmask16 m = d - j >= 16 ? 0xffff : __mmask16((1u << (d - j)) - 1);
    const __m512 v = _mm512_maskz_loadu_ps(m, x + j);
    bad |= _mm512_cmp_ps_mask(_mm512_sub_ps(v, v), _mm512_setzero_ps(),
                              _CMP_NEQ_UQ);  // inf - inf and NaN
    // Clipped as floats: the conversion turns a value beyond int32 into INT32_MIN, the wrong end
    // for a large one.
    const __m512 centered = _mm512_sub_ps(v, _mm512_maskz_loadu_ps(m, center + j));
    const __m512 f =
        _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(_mm512_sub_ps(centered, md), sc), lo), hi);
    _mm512_mask_cvtsepi32_storeu_epi8(code + j, m, _mm512_cvtps_epi32(f));
  }
  const __m512i ones8 = _mm512_set1_epi8(1), offset = _mm512_set1_epi8(char(kOffset));
  __m512i nn = _mm512_setzero_si512(), ss = nn;
  for (size_t j = 0; j < stride; j += 64) {
    const __m512i q = _mm512_maskz_loadu_epi8(Tail64(stride - j), code + j);
    ss = AddDot(ss, ones8, q);
    nn = AddDot(nn, _mm512_add_epi8(q, offset), q);  // (q + kOffset) q
  }
  *sum = _mm512_reduce_add_epi32(ss);
  *norm = _mm512_reduce_add_epi32(nn) - kOffset * *sum;
  return bad == 0;
}

// Up to 48 rows as unsigned bytes (q + kOffset), 4 bytes of each row per group of 192; missing rows
// are zero codes.
PIPNN_AVX512 void PackPanel(const int8_t* const* rows, size_t m, size_t stride, uint8_t* out) {
  const __m512i offset = _mm512_set1_epi8(char(kOffset));
  const size_t G = stride / 4;
  for (size_t v = 0; v < 3; v++) {
    for (size_t g = 0; g < G; g += 16) {
      const size_t ng = std::min<size_t>(16, G - g);
      const __mmask64 tm = Tail64(ng * 4);
      __m512i r[16];
      for (size_t i = 0; i < 16; i++) {
        const size_t p = v * 16 + i;
        r[i] = _mm512_add_epi8(
            p < m ? _mm512_maskz_loadu_epi8(tm, rows[p] + g * 4) : _mm512_setzero_si512(), offset);
      }
      __m512i t[16];
      for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
      }
      for (int i = 0; i < 16; i += 4) {
        r[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
        r[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
        r[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        r[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
      }
      for (int i = 0; i < 4; i++) {
        t[i] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0x88);
        t[i + 4] = _mm512_shuffle_i32x4(r[i], r[i + 4], 0xdd);
        t[i + 8] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0x88);
        t[i + 12] = _mm512_shuffle_i32x4(r[i + 8], r[i + 12], 0xdd);
      }
      for (int i = 0; i < 4; i++) {
        r[i] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0x88);
        r[i + 8] = _mm512_shuffle_i32x4(t[i], t[i + 8], 0xdd);
        r[i + 4] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0x88);
        r[i + 12] = _mm512_shuffle_i32x4(t[i + 4], t[i + 12], 0xdd);
      }
      for (size_t j = 0; j < ng; j++) _mm512_store_si512(out + (g + j) * 192 + v * 64, r[j]);
    }
  }
}

PIPNN_AVX512 void TileN(int mr, const int8_t* const* a, const uint8_t* panel, size_t G,
                        __m512i acc[kMr][3]) {
  switch (mr) {
    case 8:
      return Tile<8>(a, panel, G, acc);
    case 7:
      return Tile<7>(a, panel, G, acc);
    case 6:
      return Tile<6>(a, panel, G, acc);
    case 5:
      return Tile<5>(a, panel, G, acc);
    case 4:
      return Tile<4>(a, panel, G, acc);
    case 3:
      return Tile<3>(a, panel, G, acc);
    case 2:
      return Tile<2>(a, panel, G, acc);
    default:
      return Tile<1>(a, panel, G, acc);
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

// Each panel of 48 rows meets the rows from its first one on, so a pair is computed once and
// offered to both ends.
PIPNN_AVX512 void BlockKnn(const Rows8& r, const int32_t* ids, size_t s, int k, Scratch* sc,
                           int32_t* nn_idx, int32_t* nn_dist) {
  const size_t G = r.stride / 4;
  uint8_t* panel = sc->panel.Get<uint8_t>(G * 192);
  sc->rows.resize(s);
  sc->thr.assign(s + kNr, kFar);
  sc->corr.assign(s + kNr, 0);
  sc->norm.resize(s);
  const int8_t** rows = sc->rows.data();
  int32_t *thr = sc->thr.data(), *corr = sc->corr.data(), *norm = sc->norm.data();
  for (size_t i = 0; i < s; i++) {
    rows[i] = r.row(ids[i]);
    // dot(row i, panel j + kOffset) = xi.xj + kOffset * sum(xi): the row side carries the
    // correction.
    corr[i] = r.pair_terms()[ids[i]];
    norm[i] = corr[i] + 2 * kOffset * r.sum[ids[i]];
  }
  std::fill(nn_idx, nn_idx + s * k, -1);
  std::fill(nn_dist, nn_dist + s * k, kFar);
  __m512i acc[kMr][3];
  alignas(64) int32_t dist[kNr];
  for (size_t j0 = 0; j0 < s; j0 += kNr) {
    const size_t m = std::min(kNr, s - j0);
    PackPanel(&rows[j0], m, r.stride, panel);
    const uint64_t valid = m >= 48 ? (1ull << 48) - 1 : (1ull << m) - 1;
    const __m512i c0 = _mm512_loadu_si512(corr + j0), c1 = _mm512_loadu_si512(corr + j0 + 16),
                  c2 = _mm512_loadu_si512(corr + j0 + 32);
    for (size_t i = j0; i < s; i += kMr) {
      const int mr = int(std::min<size_t>(kMr, s - i));
      TileN(mr, &rows[i], panel, G, acc);
      for (int t = 0; t < mr; t++) {
        const size_t ii = i + t;
        const __m512i ni = _mm512_set1_epi32(norm[ii]);
        const __m512i d0 =
            _mm512_sub_epi32(_mm512_add_epi32(ni, c0), _mm512_slli_epi32(acc[t][0], 1));
        const __m512i d1 =
            _mm512_sub_epi32(_mm512_add_epi32(ni, c1), _mm512_slli_epi32(acc[t][1], 1));
        const __m512i d2 =
            _mm512_sub_epi32(_mm512_add_epi32(ni, c2), _mm512_slli_epi32(acc[t][2], 1));
        const __m512i ti = _mm512_set1_epi32(thr[ii]);
        uint64_t hit = uint64_t(_mm512_cmplt_epi32_mask(d0, ti)) |
                       uint64_t(_mm512_cmplt_epi32_mask(d1, ti)) << 16 |
                       uint64_t(_mm512_cmplt_epi32_mask(d2, ti)) << 32;
        hit &= valid;
        const bool diag = ii < j0 + m;
        uint64_t col = 0;
        if (diag) {
          hit &= ~(1ull << (ii - j0));
        } else {
          col = uint64_t(_mm512_cmplt_epi32_mask(d0, _mm512_loadu_si512(thr + j0))) |
                uint64_t(_mm512_cmplt_epi32_mask(d1, _mm512_loadu_si512(thr + j0 + 16))) << 16 |
                uint64_t(_mm512_cmplt_epi32_mask(d2, _mm512_loadu_si512(thr + j0 + 32))) << 32;
          col &= valid;
        }
        if (!(hit | col)) continue;
        _mm512_store_si512(dist, d0);
        _mm512_store_si512(dist + 16, d1);
        _mm512_store_si512(dist + 32, d2);
        if (hit) {
          int32_t *D = nn_dist + ii * k, *I = nn_idx + ii * k;
          for (uint64_t h = hit; h; h &= h - 1) {
            const int b = __builtin_ctzll(h);
            Insert(D, I, k, dist[b], int32_t(j0 + b));
          }
          thr[ii] = D[k - 1];
        }
        for (; col; col &= col - 1) {
          const int b = __builtin_ctzll(col);
          const size_t j = j0 + b;
          Insert(nn_dist + j * k, nn_idx + j * k, k, dist[b], int32_t(ii));
          thr[j] = nn_dist[j * k + k - 1];
        }
      }
    }
  }
}

PIPNN_AVX512 void PackCenters(const Rows8& r, const int32_t* centers, size_t count, Centers8* out) {
  const size_t np = (count + kNr - 1) / kNr, psz = r.stride / 4 * 192;
  out->count = count;
  uint8_t* panels = out->panels.Get<uint8_t>(np * psz);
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

PIPNN_AVX512 void AssignCenters(const Rows8& r, const int32_t* ids, size_t S, const Centers8& c,
                                int f, Scratch* sc, uint16_t* out) {
  constexpr size_t kBatch = 128;
  const size_t G = r.stride / 4, np = (c.count + kNr - 1) / kNr, psz = G * 192;
  const uint8_t* panels = c.panels.data<uint8_t>();
  sc->top_dist.resize(kBatch * f);
  sc->top_idx.resize(kBatch * f);
  int32_t *D = sc->top_dist.data(), *I = sc->top_idx.data();
  __m512i acc[kMr][3];
  alignas(64) int32_t dist[kNr];
  const int8_t* rows[kBatch];
  for (size_t b0 = 0; b0 < S; b0 += kBatch) {
    const size_t nb = std::min(kBatch, S - b0);
    for (size_t i = 0; i < nb; i++) {
      rows[i] = r.row(ids[b0 + i]);
      _mm_prefetch(reinterpret_cast<const char*>(rows[i]), _MM_HINT_T1);
    }
    std::fill(D, D + kBatch * f, kFar);
    std::fill(I, I + kBatch * f, 0);
    for (size_t p = 0; p < np; p++) {
      const size_t m = std::min(kNr, c.count - p * kNr);
      const uint64_t valid = (1ull << m) - 1;
      const int32_t* cr = c.corr.data() + p * kNr;
      const __m512i c0 = _mm512_loadu_si512(cr), c1 = _mm512_loadu_si512(cr + 16),
                    c2 = _mm512_loadu_si512(cr + 32);
      for (size_t i = 0; i < nb; i += kMr) {
        const int mr = int(std::min<size_t>(kMr, nb - i));
        TileN(mr, rows + i, panels + p * psz, G, acc);
        for (int t = 0; t < mr; t++) {
          int32_t *Dt = D + (i + t) * f, *It = I + (i + t) * f;
          const __m512i ti = _mm512_set1_epi32(Dt[f - 1]);
          // The terms of the row alone do not change its order of centers, but without them the
          // sum can pass 32 bits where the distance fits.
          const int32_t id = ids[b0 + i + t];
          const __m512i ni = _mm512_set1_epi32(r.norm[id] + 2 * kOffset * r.sum[id]);
          const __m512i d0 =
              _mm512_sub_epi32(_mm512_add_epi32(ni, c0), _mm512_slli_epi32(acc[t][0], 1));
          const __m512i d1 =
              _mm512_sub_epi32(_mm512_add_epi32(ni, c1), _mm512_slli_epi32(acc[t][1], 1));
          const __m512i d2 =
              _mm512_sub_epi32(_mm512_add_epi32(ni, c2), _mm512_slli_epi32(acc[t][2], 1));
          uint64_t hit = uint64_t(_mm512_cmplt_epi32_mask(d0, ti)) |
                         uint64_t(_mm512_cmplt_epi32_mask(d1, ti)) << 16 |
                         uint64_t(_mm512_cmplt_epi32_mask(d2, ti)) << 32;
          hit &= valid;
          if (!hit) continue;
          _mm512_store_si512(dist, d0);
          _mm512_store_si512(dist + 16, d1);
          _mm512_store_si512(dist + 32, d2);
          for (; hit; hit &= hit - 1) {
            const int b = __builtin_ctzll(hit);
            Insert(Dt, It, f, dist[b], int32_t(p * kNr + b));
          }
        }
      }
    }
    for (size_t i = 0; i < nb * f; i++) out[b0 * f + i] = uint16_t(I[i]);
  }
}

// Distances of row a to four rows. Inlined by hand: GCC leaves it a call in some of its callers.
PIPNN_AVX512 __attribute__((always_inline)) inline void Dist4(const Rows8& r, int32_t a,
                                                              const int32_t* b, int32_t* dis) {
  const int8_t* const rows[4] = {r.row(b[0]), r.row(b[1]), r.row(b[2]), r.row(b[3])};
  __m512i s[4];
  RowDots<4>(r.row(a), rows, r.stride, s);
  const __m512i t0 = _mm512_unpacklo_epi32(s[0], s[1]), t1 = _mm512_unpackhi_epi32(s[0], s[1]);
  const __m512i t2 = _mm512_unpacklo_epi32(s[2], s[3]), t3 = _mm512_unpackhi_epi32(s[2], s[3]);
  const __m512i q = _mm512_add_epi32(
      _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t2), _mm512_unpackhi_epi64(t0, t2)),
      _mm512_add_epi32(_mm512_unpacklo_epi64(t1, t3), _mm512_unpackhi_epi64(t1, t3)));
  const __m256i h = _mm256_add_epi32(_mm512_castsi512_si256(q), _mm512_extracti64x4_epi64(q, 1));
  alignas(16) int32_t dot[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(dot),
                  _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1)));
  const int32_t* term = r.pair_terms();
  for (int t = 0; t < 4; t++) {
    dis[t] = term[a] + term[b[t]] + 2 * kOffset * r.sum[b[t]] - 2 * dot[t];
  }
}

PIPNN_AVX512 __attribute__((always_inline)) inline int32_t Dist1(const Rows8& r, int32_t a,
                                                                 int32_t b) {
  const int8_t* const row = r.row(b);
  __m512i s[1];
  RowDots<1>(r.row(a), &row, r.stride, s);
  const int32_t* term = r.pair_terms();
  return term[a] + term[b] + 2 * kOffset * r.sum[b] - 2 * _mm512_reduce_add_epi32(s[0]);
}

PIPNN_AVX512 void Distances(const Rows8& r, int32_t a, const int32_t* b, size_t count, Scratch*,
                            int32_t* dis) {
  for (size_t t = 4; t < std::min<size_t>(8, count); t++) {
    _mm_prefetch(reinterpret_cast<const char*>(r.row(b[t])), _MM_HINT_T0);
  }
  size_t j = 0;
  for (; j + 4 <= count; j += 4) {
    for (size_t t = j + 8; t < std::min(j + 12, count); t++) {
      _mm_prefetch(reinterpret_cast<const char*>(r.row(b[t])), _MM_HINT_T0);
    }
    Dist4(r, a, b + j, dis + j);
  }
  for (; j < count; j++) dis[j] = Dist1(r, a, b[j]);
}

// The distances are compared as floats, as HNSW compares the float distances its storage returns.
PIPNN_AVX512 void Prune(const Rows8& r, int32_t x, const int32_t* cand, size_t l, int R,
                        Scratch* sc, int32_t* out) {
  sc->dx.resize(l);
  sc->order.resize(l);
  sc->selected.resize(l);
  int32_t *dx = sc->dx.data(), *sel = sc->selected.data();
  int* order = sc->order.data();
  size_t j = 0;
  for (; j + 4 <= l; j += 4) {
    for (size_t t = j + 4; t < std::min(j + 8, l); t++) {
      _mm_prefetch(reinterpret_cast<const char*>(r.row(cand[t])), _MM_HINT_T0);
    }
    Dist4(r, x, cand + j, dx + j);
  }
  for (; j < l; j++) dx[j] = Dist1(r, x, cand[j]);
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
      Dist4(r, cand[c], sel + y, dyc);
      kept = !(float(dyc[0]) < dxc || float(dyc[1]) < dxc || float(dyc[2]) < dxc ||
               float(dyc[3]) < dxc);
    }
    for (; kept && y < na; y++) kept = !(float(Dist1(r, cand[c], sel[y])) < dxc);
    if (kept) sel[na++] = cand[c];
  }
  std::copy(sel, sel + na, out);
  std::fill(out + na, out + R, -1);
}

inline bool Less(uint16_t ka, int32_t ia, uint16_t kb, int32_t ib) {
  return ka < kb || (ka == kb && ia < ib);
}

PIPNN_AVX512 inline void OfferImpl(const Pool8& r, int32_t cand, uint16_t h, uint16_t k) {
  uint16_t *bucket = r.bucket, *key = r.key;
  int32_t* id = r.id;
  uint8_t *count = r.count, *farthest = r.farthest;
  const int cap = r.capacity;
  const int n = *count;
  // A full pool takes nothing that is not below its largest.
  if (n == cap && *farthest != kNoFarthest && !Less(k, cand, key[*farthest], id[*farthest])) return;
  const __m512i hv = _mm512_set1_epi16(short(h));
  for (int i = 0; i < n; i += 32) {
    const __mmask32 lm = n - i >= 32 ? ~0u : (1u << (n - i)) - 1;
    const __mmask32 eq =
        _mm512_mask_cmpeq_epi16_mask(lm, hv, _mm512_maskz_loadu_epi16(lm, bucket + i));
    if (!eq) continue;
    // Its bucket is taken: the smaller of the two stays.
    const int z = i + __builtin_ctz(eq);
    if (!Less(k, cand, key[z], id[z])) return;
    id[z] = cand;
    key[z] = k;
    if (*farthest == z) *farthest = kNoFarthest;
    return;
  }
  if (n < cap) {
    bucket[n] = h;
    key[n] = k;
    id[n] = cand;
    *count = uint8_t(n + 1);
    *farthest = kNoFarthest;
    return;
  }
  // A new bucket in a full pool replaces the largest (key, id) if it is below it.
  int z = *farthest;
  if (z == kNoFarthest) {
    __m512i mx = _mm512_setzero_si512();
    for (int i = 0; i < n; i += 32) {
      const __mmask32 lm = n - i >= 32 ? ~0u : (1u << (n - i)) - 1;
      mx = _mm512_max_epu16(mx, _mm512_maskz_loadu_epi16(lm, key + i));
    }
    alignas(64) uint16_t t[32];
    _mm512_store_si512(t, mx);
    const uint16_t top = *std::max_element(t, t + 32);
    const __m512i tv = _mm512_set1_epi16(short(top));
    z = -1;
    for (int i = 0; i < n; i += 32) {
      const __mmask32 lm = n - i >= 32 ? ~0u : (1u << (n - i)) - 1;
      __mmask32 eq = _mm512_mask_cmpeq_epi16_mask(lm, tv, _mm512_maskz_loadu_epi16(lm, key + i));
      for (; eq; eq &= eq - 1) {
        const int c = i + __builtin_ctz(eq);
        if (z < 0 || id[c] > id[z]) z = c;
      }
    }
    *farthest = uint8_t(z);
  }
  if (!Less(k, cand, key[z], id[z])) return;
  bucket[z] = h;
  key[z] = k;
  id[z] = cand;
  *farthest = kNoFarthest;
}

PIPNN_AVX512 void Offer(const Pool8& pool, int32_t cand, uint16_t bucket, uint16_t key) {
  OfferImpl(pool, cand, bucket, key);
}

// The bucket of candidate `other` in the pool of the row whose sketch is pa.
PIPNN_AVX512 inline uint16_t Bucket(const float* sk, __m512 pa, int32_t other, unsigned mask) {
  const __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(sk + size_t(other) * 16), pa);
  return uint16_t(_mm512_cmp_ps_mask(diff, _mm512_setzero_ps(), _CMP_GE_OQ) & mask);
}

PIPNN_AVX512 void OfferBlock(const int32_t* ids, size_t s, int k, const int32_t* nn_idx,
                             const uint16_t* nn_key, const uint16_t* nn_rev_key,
                             const float* sketch, unsigned bucket_mask, const PoolTable& table,
                             Scratch* sc) {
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
    _mm512_storeu_ps(sk + i * 16, _mm512_loadu_ps(sketch + size_t(ids[i]) * 16));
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
    const __m512 pa = _mm512_loadu_ps(sk + a * 16);
    while (lock->exchange(1, std::memory_order_acquire)) {
      while (lock->load(std::memory_order_relaxed)) _mm_pause();
    }
    for (size_t t = a * k; t < (a + 1) * k && nn_idx[t] >= 0; t++) {
      OfferImpl(pool, ids[nn_idx[t]], Bucket(sk, pa, nn_idx[t], bucket_mask), nn_key[t]);
    }
    for (int32_t t = off[a]; t < off[a + 1]; t++) {
      OfferImpl(pool, ids[sc->rev_src[t]], Bucket(sk, pa, sc->rev_src[t], bucket_mask),
                sc->rev_key[t]);
    }
    lock->store(0, std::memory_order_release);
  }
}

}  // namespace
}  // namespace pipnn
}  // namespace tenann
