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

#include "tenann/index/internal/sq8_fold.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <typeinfo>
#include <vector>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/index_io.h"
#include "faiss/impl/io.h"
#include "gtest/gtest.h"
#include "tenann/index/internal/sq_fold_kernels.h"

namespace tenann {

namespace {

constexpr int kRows = 2000;
constexpr int kQueries = 50;
constexpr int kTopK = 10;

std::vector<float> RandomRows(int n, int d, uint32_t seed, int spread = 7) {
  std::mt19937 rng(seed);
  // Components on different scales, so every dimension gets its own code range.
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> rows(static_cast<size_t>(n) * d);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < d; j++) {
      rows[static_cast<size_t>(i) * d + j] = dist(rng) * (1.0F + j % spread) + 0.1F * (j % 3);
    }
  }
  return rows;
}

// One dimension 100 times wider than the rest: weights too far apart for one int16 scale.
std::vector<float> DominantRows(int n, int d, uint32_t seed) {
  auto rows = RandomRows(n, d, seed, 2);
  for (int i = 0; i < n; i++) rows[static_cast<size_t>(i) * d] *= 100.0F;
  return rows;
}

std::unique_ptr<faiss::IndexHNSWSQ> BuildSq8(int d, faiss::MetricType metric,
                                            faiss::ScalarQuantizer::QuantizerType qtype, const std::vector<float>& rows) {
  auto index = std::make_unique<faiss::IndexHNSWSQ>(d, qtype, 16, metric);
  index->hnsw.efConstruction = 40;
  index->train(kRows, rows.data());
  index->add(kRows, rows.data());
  index->hnsw.efSearch = 64;
  return index;
}

/// The k distances of every query, as the index answers them.
std::vector<float> Search(const faiss::Index& index, const std::vector<float>& queries, std::vector<faiss::idx_t>* ids) {
  std::vector<float> distances(static_cast<size_t>(kQueries) * kTopK);
  ids->assign(distances.size(), -1);
  index.search(kQueries, queries.data(), kTopK, distances.data(), ids->data());
  return distances;
}

// The fold has kernels for AVX2 with FMA, and for any arm64 CPU.
bool CpuCanFold() { return PickFoldKernels(8, 16) != nullptr; }

}  // namespace

void ExpectFoldedSearchMatchesStock(faiss::MetricType metric, bool dominant) {
  for (int d : {32, 48, 1024}) {
    const auto rows = dominant ? DominantRows(kRows, d, 7) : RandomRows(kRows, d, 7);
    const auto queries = dominant ? DominantRows(kQueries, d, 11) : RandomRows(kQueries, d, 11);
    auto index = BuildSq8(d, metric, faiss::ScalarQuantizer::QT_8bit, rows);
    std::vector<faiss::idx_t> stock_ids;
    const auto stock = Search(*index, queries, &stock_ids);

    const faiss::Index* before = index->storage;
    FoldSq8Storage(index.get());
    ASSERT_NE(before, index->storage) << "d=" << d;
    ASSERT_EQ(kRows, index->storage->ntotal);

    std::vector<faiss::idx_t> folded_ids;
    const auto folded = Search(*index, queries, &folded_ids);
    int same = 0;
    for (size_t i = 0; i < stock.size(); i++) {
      if (metric == faiss::METRIC_L2) {
        // The float kernels: faiss' distances up to float rounding.
        EXPECT_NEAR(stock[i], folded[i], 1e-4F * (1.0F + std::fabs(stock[i]))) << "d=" << d << " i=" << i;
        same += stock_ids[i] == folded_ids[i];
        continue;
      }
      if (stock_ids[i] != folded_ids[i]) continue;  // a near tie the int16 rounding broke the other way
      // The int16 kernels round each multiplier to half a step of the largest one.
      EXPECT_NEAR(stock[i], folded[i], 1e-3F * (1.0F + std::fabs(stock[i]))) << "d=" << d << " i=" << i;
      same++;
    }
    // Ties broken by rounding may swap two neighbours; nothing else can differ.
    EXPECT_GE(same, static_cast<int>(stock.size() * 0.98)) << "d=" << d;
  }
}

// Every kernel of every level this CPU has against the sum it stands for. The int16 ones are exact sums, compared as
// such: with codes and multipliers as large as they come, at the longest rows, a lane that overflowed would show.
TEST(Sq8FoldTest, KernelsMatchPlainLoops) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> real(-1.0f, 1.0f);
  int levels = 0;
  for (const char* level : {"avx2", "avx512", "neon", "dotprod"}) {
    const FoldKernels* k = FoldKernelsOf(level);
    if (k == nullptr) continue;
    ++levels;
    // Multiples of 64 suit every level; the 16-byte ones take any multiple of 16 bytes too.
    std::vector<size_t> dims = {64, 128, 768, 1024, 1536, 4096};
    if (std::string(level) != "avx512") dims.insert(dims.end(), {32, 96, 160, 224});
    for (size_t d : dims) {
      SCOPED_TRACE(std::string(level) + " d=" + std::to_string(d));
      std::vector<uint8_t> codes(5 * d);
      for (auto& c : codes) c = rng() & 0xFF;
      const uint8_t* c4[4] = {&codes[0], &codes[d], &codes[2 * d], &codes[3 * d]};
      const uint8_t* other = &codes[4 * d];
      std::vector<float> q(d), sc(d), off(d);
      for (size_t j = 0; j < d; ++j) q[j] = real(rng), sc[j] = 0.01f * (1.5f + real(rng)), off[j] = real(rng);
      const auto near = [d](float got, double want, double size) { EXPECT_NEAR(got, want, 1e-5 * (size + 1)) << d; };

      float dot4[4], l24[4];
      k->dot_x4(c4, q.data(), d, dot4);
      k->l2_x4(c4, q.data(), sc.data(), d, l24);
      for (int i = 0; i < 4; ++i) {
        double dot = 0, dot_size = 0, l2 = 0, l2_sym = 0, ip_sym = 0, ip_size = 0;
        for (size_t j = 0; j < d; ++j) {
          const double c = c4[i][j], o = other[j], s = sc[j];
          dot += q[j] * c, dot_size += std::fabs(q[j] * c);
          l2 += (q[j] - s * c) * (q[j] - s * c);
          l2_sym += s * (c - o) * s * (c - o);
          ip_sym += (off[j] + s * c) * (off[j] + s * o), ip_size += std::fabs((off[j] + s * c) * (off[j] + s * o));
        }
        near(k->dot(c4[i], q.data(), d), dot, dot_size);
        near(dot4[i], dot, dot_size);
        near(k->l2(c4[i], q.data(), sc.data(), d), l2, l2);
        near(l24[i], l2, l2);
        near(k->l2_sym(c4[i], other, sc.data(), d), l2_sym, l2_sym);
        near(k->ip_sym(c4[i], other, sc.data(), off.data(), d), ip_sym, ip_size);
      }

      // The same bytes as 4-bit codes of 2d dimensions: even ones in the low nibbles, odd ones in the high.
      std::vector<float> so(d), oo(d);
      for (size_t j = 0; j < d; ++j) so[j] = 0.1f * (1.5f + real(rng)), oo[j] = real(rng);
      for (int i = 0; i < 4; ++i) {
        double norm = 0, l2 = 0, ip = 0, ip_size = 0;
        for (size_t j = 0; j < d; ++j) {
          const double e1 = c4[i][j] & 15, e2 = other[j] & 15, o1 = c4[i][j] >> 4, o2 = other[j] >> 4;
          norm += std::pow(sc[j] * e1, 2) + std::pow(so[j] * o1, 2);
          l2 += std::pow(sc[j] * (e1 - e2), 2) + std::pow(so[j] * (o1 - o2), 2);
          const double pe = (off[j] + sc[j] * e1) * (off[j] + sc[j] * e2);
          const double po = (oo[j] + so[j] * o1) * (oo[j] + so[j] * o2);
          ip += pe + po, ip_size += std::fabs(pe) + std::fabs(po);
        }
        near(k->norm_4bit(c4[i], sc.data(), so.data(), d), norm, norm);
        near(k->sym_4bit(c4[i], other, sc.data(), so.data(), off.data(), oo.data(), d, true), l2, l2);
        near(k->sym_4bit(c4[i], other, sc.data(), so.data(), off.data(), oo.data(), d, false), ip, ip_size);
      }
    }

    for (size_t d : {size_t(64), size_t(1024), size_t(1) << 18}) {
      const int64_t steps8 = (d + 15) / 16, steps4 = (2 * d + 31) / 32;
      const int max8 = std::min<int64_t>(32767, INT32_MAX / (2 * 255 * steps8));
      const int max4 = std::min<int64_t>(32767, INT32_MAX / (4 * 15 * steps4));
      for (int fill = 0; fill < 5; ++fill) {  // random; then all codes 255 with multipliers at a limit
        SCOPED_TRACE(std::string(level) + " int16 d=" + std::to_string(d) + " fill=" + std::to_string(fill));
        std::vector<uint8_t> codes(4 * d, 255);
        if (fill == 0) {
          for (auto& c : codes) c = rng() & 0xFF;
        }
        const auto multipliers = [&](int max) {
          std::vector<int16_t> a(d);
          for (auto& v : a) {
            v = fill == 0 ? static_cast<int>(rng() % (2 * max + 1)) - max
                          : (fill == 1 ? max : (fill == 2 ? -max : (fill == 3 ? std::min(max, 255) : -1)));
          }
          return a;
        };
        const std::vector<int16_t> a = multipliers(max8), ae = multipliers(max4), ao = multipliers(max4);
        const uint8_t* c4[4] = {&codes[0], &codes[d], &codes[2 * d], &codes[3 * d]};
        float got8[4], got4[4];
        k->dot_i16_x4(c4, a.data(), d, got8);
        k->dot_4bit_x4(c4, ae.data(), ao.data(), d, got4);
        for (int i = 0; i < 4; ++i) {
          int64_t want8 = 0, want4 = 0;
          for (size_t j = 0; j < d; ++j) {
            want8 += int64_t(a[j]) * c4[i][j];
            want4 += int64_t(ae[j]) * (c4[i][j] & 15) + int64_t(ao[j]) * (c4[i][j] >> 4);
          }
          // The x86 kernels add their lanes as floats, the arm64 ones as integers.
          const bool exact = std::string(level) == "neon" || std::string(level) == "dotprod";
          const double tol8 = exact ? 0 : 1e-6 * 255.0 * max8 * d, tol4 = exact ? 0 : 1e-6 * 30.0 * max4 * d;
          EXPECT_NEAR(got8[i], static_cast<float>(want8), tol8);
          EXPECT_NEAR(k->dot_i16(c4[i], a.data(), d), static_cast<float>(want8), tol8);
          EXPECT_NEAR(got4[i], static_cast<float>(want4), tol4);
          EXPECT_NEAR(k->dot_4bit(c4[i], ae.data(), ao.data(), d), static_cast<float>(want4), tol4);
        }
      }
    }
  }
  if (levels == 0) GTEST_SKIP() << "no kernels for this CPU";
}

#if defined(__aarch64__)
// The dot product kernels where the CPU has them, but only up to the 2^18 dimensions their lanes hold.
TEST(Sq8FoldTest, Arm64KernelsForTheDimension) {
  const FoldKernels* neon = FoldKernelsOf("neon");
  const FoldKernels* dotprod = FoldKernelsOf("dotprod");
  ASSERT_NE(nullptr, neon);
  for (int bits : {8, 4}) {
    EXPECT_EQ(dotprod != nullptr ? dotprod : neon, PickFoldKernels(bits, size_t(1) << 18));
    EXPECT_EQ(neon, PickFoldKernels(bits, (size_t(1) << 18) + 64));
  }
}
#endif

// The folded storage answers the same distances as faiss's own SQ8 inner product and L2, up to the int16 rounding
// of the query (inner product) or float rounding (L2), and so the same neighbours: the search walks the same graph
// with the same comparisons. Under inner product, dimension weights alike take the int16 kernels; one dimension
// 100x wider, the float kernels.
TEST(Sq8FoldTest, FoldedSearchMatchesStock) {
  if (!CpuCanFold()) GTEST_SKIP() << "no kernels for this CPU";
  for (bool dominant : {false, true}) {
    ExpectFoldedSearchMatchesStock(faiss::METRIC_INNER_PRODUCT, dominant);
    ExpectFoldedSearchMatchesStock(faiss::METRIC_L2, dominant);
  }
}

void ExpectAddsAfterTheFoldAsStock(faiss::MetricType metric, faiss::ScalarQuantizer::QuantizerType qtype) {
  const int d = 64;
  const auto rows = RandomRows(kRows, d, 17);
  const auto more = RandomRows(kRows, d, 19);
  const auto queries = RandomRows(kQueries, d, 23);
  auto stock = BuildSq8(d, metric, qtype, rows);
  auto folded = BuildSq8(d, metric, qtype, rows);
  const faiss::Index* before = folded->storage;
  FoldSq8Storage(folded.get());
  ASSERT_NE(before, folded->storage);
  stock->add(kRows, more.data());
  folded->add(kRows, more.data());
  ASSERT_EQ(2 * kRows, folded->storage->ntotal);

  auto* stock_codes = dynamic_cast<faiss::IndexFlatCodes*>(stock->storage);
  auto* folded_codes = dynamic_cast<faiss::IndexFlatCodes*>(folded->storage);
  ASSERT_NE(nullptr, stock_codes);
  ASSERT_NE(nullptr, folded_codes);
  std::unique_ptr<faiss::FlatCodesDistanceComputer> a(stock_codes->get_FlatCodesDistanceComputer());
  std::unique_ptr<faiss::FlatCodesDistanceComputer> b(folded_codes->get_FlatCodesDistanceComputer());
  for (faiss::idx_t i = 0; i < 2 * kRows; i += 97) {
    for (faiss::idx_t j = 1; j < 2 * kRows; j += 131) {
      const float x = a->symmetric_dis(i, j);
      EXPECT_NEAR(x, b->symmetric_dis(i, j), 1e-4F * (1.0F + std::fabs(x))) << "i=" << i << " j=" << j;
    }
  }

  std::vector<faiss::idx_t> stock_ids, folded_ids;
  const auto x = Search(*stock, queries, &stock_ids);
  const auto y = Search(*folded, queries, &folded_ids);
  int shared = 0;
  for (int q = 0; q < kQueries; q++) {
    for (int i = 0; i < kTopK; i++) {
      for (int j = 0; j < kTopK; j++) {
        shared += stock_ids[q * kTopK + i] == folded_ids[q * kTopK + j];
      }
    }
  }
  // The inserts compare the new rows with the folded query distances, the same up to rounding, so the two graphs
  // may differ by a link where two distances tie; the neighbours they return are the same but for such ties.
  EXPECT_GE(shared, static_cast<int>(stock_ids.size() * 0.97));
}

// Rows added after the fold (a builder adding after its Flush) are inserted with code-to-code distances decoded in
// registers, faiss' values up to float rounding, and the grown index still answers as a stock index grown the same
// way.
TEST(Sq8FoldTest, AddsAfterTheFoldAsStock) {
  if (!CpuCanFold()) GTEST_SKIP() << "no kernels for this CPU";
  // Two graphs built by several threads differ even over the same distances: one thread, so that only the fold can
  // make a difference.
  const int threads = omp_get_max_threads();
  omp_set_num_threads(1);
  for (auto qtype : {faiss::ScalarQuantizer::QT_8bit, faiss::ScalarQuantizer::QT_4bit}) {
    ExpectAddsAfterTheFoldAsStock(faiss::METRIC_INNER_PRODUCT, qtype);
    ExpectAddsAfterTheFoldAsStock(faiss::METRIC_L2, qtype);
  }
  omp_set_num_threads(threads);
}

void ExpectCodeToCodeMatchesStock(faiss::ScalarQuantizer::QuantizerType qtype, faiss::MetricType metric, int d) {
  const auto rows = RandomRows(kRows, d, 29);
  auto stock = BuildSq8(d, metric, qtype, rows);
  auto folded = BuildSq8(d, metric, qtype, rows);
  FoldSq8Storage(folded.get());
  auto* a_codes = dynamic_cast<faiss::IndexFlatCodes*>(stock->storage);
  auto* b_codes = dynamic_cast<faiss::IndexFlatCodes*>(folded->storage);
  ASSERT_NE(nullptr, a_codes);
  ASSERT_NE(nullptr, b_codes);
  ASSERT_NE(typeid(*a_codes), typeid(*b_codes)) << "d=" << d;
  std::unique_ptr<faiss::FlatCodesDistanceComputer> a(a_codes->get_FlatCodesDistanceComputer());
  std::unique_ptr<faiss::FlatCodesDistanceComputer> b(b_codes->get_FlatCodesDistanceComputer());
  for (faiss::idx_t i = 0; i < kRows; i += 97) {
    for (faiss::idx_t j = 1; j < kRows; j += 131) {
      const float x = a->symmetric_dis(i, j);
      // An inner product near zero cancels large terms: its rounding scales with |x_i| |x_j|, not with x.
      const float tol = metric == faiss::METRIC_L2
                            ? 1e-4F * (1.0F + x)
                            : 1e-6F * (1.0F + std::sqrt(std::fabs(a->symmetric_dis(i, i) * a->symmetric_dis(j, j))));
      EXPECT_NEAR(x, b->symmetric_dis(i, j), tol)
          << "qtype=" << qtype << " metric=" << metric << " d=" << d << " i=" << i << " j=" << j;
    }
  }
}

// Code-to-code distances, which graph construction asks for, are decoded in registers: faiss' values up to float
// rounding. On x86 SQ8 at d = 48 and SQ4 at d = 32 take the AVX2 kernels, d = 1024 the AVX-512 ones where the CPU has
// them.
TEST(Sq8FoldTest, FoldedCodeToCodeMatchesStock) {
  if (!CpuCanFold()) GTEST_SKIP() << "no kernels for this CPU";
  for (auto metric : {faiss::METRIC_INNER_PRODUCT, faiss::METRIC_L2}) {
    for (int d : {48, 1024}) ExpectCodeToCodeMatchesStock(faiss::ScalarQuantizer::QT_8bit, metric, d);
    for (int d : {32, 1024}) ExpectCodeToCodeMatchesStock(faiss::ScalarQuantizer::QT_4bit, metric, d);
  }
}

// SQ4 folds the same way, its nibbles multiplied where they lie: faiss' distances up to the int16 rounding of the
// query, and so the same neighbours. A code from outside the storage is decoded, as faiss does; L2 never comes out
// below 0.
TEST(Sq8FoldTest, FoldedSq4MatchesStock) {
  if (!CpuCanFold()) GTEST_SKIP() << "no kernels for this CPU";
  for (auto metric : {faiss::METRIC_INNER_PRODUCT, faiss::METRIC_L2}) {
    for (int d : {32, 64, 1024}) {
      const auto rows = RandomRows(kRows, d, 37, 2);
      const auto queries = RandomRows(kQueries, d, 41, 2);
      auto index = BuildSq8(d, metric, faiss::ScalarQuantizer::QT_4bit, rows);
      std::vector<faiss::idx_t> stock_ids;
      const auto stock = Search(*index, queries, &stock_ids);
      auto* sq = dynamic_cast<faiss::IndexFlatCodes*>(index->storage);
      ASSERT_NE(nullptr, sq);
      const size_t cs = sq->code_size;
      const std::vector<uint8_t> outside(sq->codes.data(), sq->codes.data() + 4 * cs);
      std::vector<float> stock_outside(4);
      {
        std::unique_ptr<faiss::FlatCodesDistanceComputer> dc(sq->get_FlatCodesDistanceComputer());
        dc->set_query(queries.data());
        for (int r = 0; r < 4; r++) stock_outside[r] = dc->distance_to_code(outside.data() + r * cs);
      }
      std::vector<float> on_grid(64 * static_cast<size_t>(d));  // rows decoded: faiss' L2 to their own codes is 0
      sq->sa_decode(64, sq->codes.data(), on_grid.data());
      const faiss::Index* before = index->storage;
      FoldSq8Storage(index.get());
      ASSERT_NE(before, index->storage) << "d=" << d;
      std::unique_ptr<faiss::FlatCodesDistanceComputer> dc(
          dynamic_cast<faiss::IndexFlatCodes*>(index->storage)->get_FlatCodesDistanceComputer());
      dc->set_query(queries.data());
      for (int r = 0; r < 4; r++) {
        EXPECT_NEAR(stock_outside[r], dc->distance_to_code(outside.data() + r * cs),
                    1e-4F * (1.0F + std::fabs(stock_outside[r])))
            << "d=" << d << " r=" << r;
      }
      if (metric == faiss::METRIC_L2) {
        for (int r = 0; r < 64; r++) {
          dc->set_query(on_grid.data() + static_cast<size_t>(r) * d);
          EXPECT_GE((*dc)(r), 0.0F) << "d=" << d << " r=" << r;
        }
      }
      std::vector<faiss::idx_t> folded_ids;
      const auto folded = Search(*index, queries, &folded_ids);
      int same = 0;
      for (size_t i = 0; i < stock.size(); i++) {
        if (stock_ids[i] != folded_ids[i]) continue;  // a near tie the rounding broke the other way
        EXPECT_NEAR(stock[i], folded[i], 1e-3F * (1.0F + std::fabs(stock[i]))) << "d=" << d << " i=" << i;
        same++;
      }
      EXPECT_GE(same, static_cast<int>(stock.size() * 0.98)) << "d=" << d;
    }
  }
}

// Under an IDMap, as tenann wraps an index that carries row ids, the HNSW inside is folded.
TEST(Sq8FoldTest, FoldsThroughAnIdMap) {
  if (!CpuCanFold()) GTEST_SKIP() << "no kernels for this CPU";
  const int d = 64;
  const auto rows = RandomRows(kRows, d, 3);
  auto* hnsw = new faiss::IndexHNSWSQ(d, faiss::ScalarQuantizer::QT_8bit, 16, faiss::METRIC_INNER_PRODUCT);
  faiss::IndexIDMap map(hnsw);
  map.own_fields = true;
  std::vector<faiss::idx_t> ids(kRows);
  for (int i = 0; i < kRows; i++) {
    ids[i] = 1000 + i;
  }
  map.train(kRows, rows.data());
  map.add_with_ids(kRows, rows.data(), ids.data());
  const faiss::Index* before = hnsw->storage;
  FoldSq8Storage(&map);
  EXPECT_NE(before, hnsw->storage);
}

// Only QT_8bit and QT_4bit codes under inner product or L2, in a width the kernels step through, with finite
// ranges, neither huge nor tiny, and (for SQ4, which has only the int16 kernels) dimension weights alike, are folded.
TEST(Sq8FoldTest, LeavesOtherIndexesAlone) {
  const auto rows = RandomRows(kRows, 40, 5);
  const auto rows32 = RandomRows(kRows, 32, 5);
  std::vector<std::unique_ptr<faiss::IndexHNSWSQ>> untouched;
  untouched.push_back(BuildSq8(32, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit_uniform, rows32));
  untouched.push_back(
      BuildSq8(32, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_4bit, DominantRows(kRows, 32, 5)));
  untouched.push_back(
      BuildSq8(48, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_4bit, RandomRows(kRows, 48, 5)));
  untouched.push_back(BuildSq8(40, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit, rows));
  auto huge = RandomRows(kRows, 32, 5);
  for (auto& v : huge) v *= 1e30F;
  untouched.push_back(BuildSq8(32, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit, huge));
  // Every range tiny: folded, the int16 scale would be 0.
  auto tiny = RandomRows(kRows, 32, 5, 2);
  for (auto& v : tiny) v *= 1e-20F;
  for (auto qtype : {faiss::ScalarQuantizer::QT_8bit, faiss::ScalarQuantizer::QT_4bit}) {
    for (auto metric : {faiss::METRIC_INNER_PRODUCT, faiss::METRIC_L2}) {
      untouched.push_back(BuildSq8(32, metric, qtype, tiny));
    }
  }
  for (auto& index : untouched) {
    const faiss::Index* before = index->storage;
    FoldSq8Storage(index.get());
    EXPECT_EQ(before, index->storage);
  }
  FoldSq8Storage(nullptr);
}

// Rows around 1e-12, the smallest ranges that are folded: the same neighbours as from faiss.
TEST(Sq8FoldTest, FoldedSmallValuesMatchStock) {
  if (!CpuCanFold()) GTEST_SKIP() << "no kernels for this CPU";
  const int d = 64;
  auto rows = RandomRows(kRows, d, 7, 2), queries = RandomRows(kQueries, d, 11, 2);
  for (auto& v : rows) v *= 1e-12F;
  for (auto& v : queries) v *= 1e-12F;
  for (auto qtype : {faiss::ScalarQuantizer::QT_8bit, faiss::ScalarQuantizer::QT_4bit}) {
    for (auto metric : {faiss::METRIC_INNER_PRODUCT, faiss::METRIC_L2}) {
      auto index = BuildSq8(d, metric, qtype, rows);
      std::vector<faiss::idx_t> stock_ids, folded_ids;
      Search(*index, queries, &stock_ids);
      const faiss::Index* before = index->storage;
      FoldSq8Storage(index.get());
      ASSERT_NE(before, index->storage) << "qtype=" << qtype << " metric=" << metric;
      Search(*index, queries, &folded_ids);
      int same = 0;
      for (size_t i = 0; i < stock_ids.size(); i++) same += stock_ids[i] == folded_ids[i];
      EXPECT_GE(same, static_cast<int>(stock_ids.size() * 0.98)) << "qtype=" << qtype << " metric=" << metric;
    }
  }
}

// A folded index is written as the plain SQ8 index it replaced: a reader without the fold reads it as before.
TEST(Sq8FoldTest, FoldedIndexWritesAsPlainSq8) {
  if (!CpuCanFold()) GTEST_SKIP() << "no kernels for this CPU";
  const int d = 32;
  const auto rows = RandomRows(kRows, d, 9);
  const auto queries = RandomRows(kQueries, d, 13);
  auto stock = BuildSq8(d, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit, rows);
  faiss::VectorIOWriter stock_bytes;
  faiss::write_index(stock.get(), &stock_bytes);

  FoldSq8Storage(stock.get());
  faiss::VectorIOWriter folded_bytes;
  faiss::write_index(stock.get(), &folded_bytes);
  EXPECT_EQ(stock_bytes.data, folded_bytes.data);

  faiss::VectorIOReader reader;
  reader.data = folded_bytes.data;
  std::unique_ptr<faiss::Index> read(faiss::read_index(&reader));
  auto* hnsw = dynamic_cast<faiss::IndexHNSW*>(read.get());
  ASSERT_NE(nullptr, hnsw);
  EXPECT_EQ(typeid(faiss::IndexScalarQuantizer), typeid(*hnsw->storage));
  std::vector<faiss::idx_t> a_ids, b_ids;
  hnsw->hnsw.efSearch = 64;
  const auto a = Search(*hnsw, queries, &a_ids);
  const auto b = Search(*stock, queries, &b_ids);
  for (size_t i = 0; i < a.size(); i++) {
    EXPECT_NEAR(a[i], b[i], 1e-4F * (1.0F + std::fabs(a[i])));
  }
}

}  // namespace tenann
