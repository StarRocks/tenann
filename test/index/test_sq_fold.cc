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

#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <typeinfo>
#include <vector>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/impl/io.h"
#include "faiss/index_io.h"
#include "gtest/gtest.h"
#include "tenann/index/internal/sq_fold.h"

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
                                             faiss::ScalarQuantizer::QuantizerType qtype,
                                             const std::vector<float>& rows) {
  auto index = std::make_unique<faiss::IndexHNSWSQ>(d, qtype, 16, metric);
  index->hnsw.efConstruction = 40;
  index->train(kRows, rows.data());
  index->add(kRows, rows.data());
  index->hnsw.efSearch = 64;
  return index;
}

/// The k distances of every query, as the index answers them.
std::vector<float> Search(const faiss::Index& index, const std::vector<float>& queries,
                          std::vector<faiss::idx_t>* ids) {
  std::vector<float> distances(static_cast<size_t>(kQueries) * kTopK);
  ids->assign(distances.size(), -1);
  index.search(kQueries, queries.data(), kTopK, distances.data(), ids->data());
  return distances;
}

bool CpuHasAvx2() {
#if !defined(__x86_64__)
  return false;
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

}  // namespace

// The folded storage answers faiss's own SQ8 inner product and L2 distances, up to the int16
// rounding of the query, and so the same neighbours: the search walks the same graph with the same
// comparisons.
TEST(SqFoldTest, FoldedSearchMatchesStock) {
  if (!CpuHasAvx2()) GTEST_SKIP() << "the fold needs AVX2 and FMA";
  // Dimension weights alike: the int16 kernels; one dimension 100x wider: the float kernels.
  for (bool dominant : {false, true})
    for (auto metric : {faiss::METRIC_INNER_PRODUCT, faiss::METRIC_L2})
      for (int d : {32, 48, 1024}) {
        const auto rows = dominant ? DominantRows(kRows, d, 7) : RandomRows(kRows, d, 7);
        const auto queries = dominant ? DominantRows(kQueries, d, 11) : RandomRows(kQueries, d, 11);
        auto index = BuildSq8(d, metric, faiss::ScalarQuantizer::QT_8bit, rows);
        std::vector<faiss::idx_t> stock_ids;
        const auto stock = Search(*index, queries, &stock_ids);

        const faiss::Index* before = index->storage;
        FoldSqStorage(index.get());
        ASSERT_NE(before, index->storage) << "d=" << d;
        ASSERT_EQ(kRows, index->storage->ntotal);

        std::vector<faiss::idx_t> folded_ids;
        const auto folded = Search(*index, queries, &folded_ids);
        int same = 0;
        for (size_t i = 0; i < stock.size(); i++) {
          if (stock_ids[i] != folded_ids[i])
            continue;  // a near tie the rounding broke the other way
          // The query is folded into int16 multipliers: each term is off by at most half a step of
          // the largest one.
          EXPECT_NEAR(stock[i], folded[i], 1e-3F * (1.0F + std::fabs(stock[i])))
              << "d=" << d << " i=" << i;
          same++;
        }
        // Ties broken by rounding may swap two neighbours; nothing else can differ.
        EXPECT_GE(same, static_cast<int>(stock.size() * 0.98)) << "d=" << d;
      }
}

// Rows added after the fold (a builder adding after its Flush) are inserted with code-to-code
// distances decoded in registers, faiss' values up to float rounding, and the grown index still
// answers as a stock index grown the same way.
TEST(SqFoldTest, AddsAfterTheFoldAsStock) {
  if (!CpuHasAvx2()) GTEST_SKIP() << "the fold needs AVX2 and FMA";
  const int d = 64;
  const auto rows = RandomRows(kRows, d, 17);
  const auto more = RandomRows(kRows, d, 19);
  const auto queries = RandomRows(kQueries, d, 23);
  auto stock = BuildSq8(d, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit, rows);
  auto folded = BuildSq8(d, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit, rows);
  const faiss::Index* before = folded->storage;
  FoldSqStorage(folded.get());
  ASSERT_NE(before, folded->storage);
  stock->add(kRows, more.data());
  folded->add(kRows, more.data());
  ASSERT_EQ(2 * kRows, folded->storage->ntotal);

  auto* stock_codes = dynamic_cast<faiss::IndexFlatCodes*>(stock->storage);
  auto* folded_codes = dynamic_cast<faiss::IndexFlatCodes*>(folded->storage);
  ASSERT_NE(nullptr, stock_codes);
  ASSERT_NE(nullptr, folded_codes);
  std::unique_ptr<faiss::FlatCodesDistanceComputer> a(stock_codes->get_FlatCodesDistanceComputer());
  std::unique_ptr<faiss::FlatCodesDistanceComputer> b(
      folded_codes->get_FlatCodesDistanceComputer());
  for (faiss::idx_t i = 0; i < 2 * kRows; i += 97) {
    for (faiss::idx_t j = 1; j < 2 * kRows; j += 131) {
      const float x = a->symmetric_dis(i, j);
      EXPECT_NEAR(x, b->symmetric_dis(i, j), 1e-4F * (1.0F + std::fabs(x)))
          << "i=" << i << " j=" << j;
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
  // The inserts compare the new rows with the folded query distances, the same up to rounding, so
  // the two graphs may differ by a link where two distances tie; the neighbours they return are the
  // same but for such ties.
  EXPECT_GE(shared, static_cast<int>(stock_ids.size() * 0.97));
}

// L2 code-to-code distances, which graph construction asks for, come from the folded kernel: faiss'
// values up to float rounding.
TEST(SqFoldTest, FoldedL2CodeToCodeMatchesStock) {
  if (!CpuHasAvx2()) GTEST_SKIP() << "the fold needs AVX2 and FMA";
  for (int d : {32, 48, 1024}) {
    const auto rows = RandomRows(kRows, d, 29);
    auto stock = BuildSq8(d, faiss::METRIC_L2, faiss::ScalarQuantizer::QT_8bit, rows);
    auto folded = BuildSq8(d, faiss::METRIC_L2, faiss::ScalarQuantizer::QT_8bit, rows);
    FoldSqStorage(folded.get());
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
        EXPECT_NEAR(x, b->symmetric_dis(i, j), 1e-4F * (1.0F + x))
            << "d=" << d << " i=" << i << " j=" << j;
      }
    }
  }
}

// SQ4 folds the same way, its nibbles multiplied where they lie: faiss' distances up to the int16
// rounding of the query, and code-to-code distances up to float rounding.
TEST(SqFoldTest, FoldedSq4MatchesStock) {
  if (!CpuHasAvx2()) GTEST_SKIP() << "the fold needs AVX2 and FMA";
  for (auto metric : {faiss::METRIC_INNER_PRODUCT, faiss::METRIC_L2})
    for (int d : {32, 64, 1024}) {
      const auto rows = RandomRows(kRows, d, 37, 2);
      const auto queries = RandomRows(kQueries, d, 41, 2);
      auto index = BuildSq8(d, metric, faiss::ScalarQuantizer::QT_4bit, rows);
      auto stock_index = BuildSq8(d, metric, faiss::ScalarQuantizer::QT_4bit, rows);
      std::vector<faiss::idx_t> stock_ids;
      const auto stock = Search(*index, queries, &stock_ids);
      const faiss::Index* before = index->storage;
      FoldSqStorage(index.get());
      ASSERT_NE(before, index->storage) << "d=" << d;
      std::vector<faiss::idx_t> folded_ids;
      const auto folded = Search(*index, queries, &folded_ids);
      int same = 0;
      for (size_t i = 0; i < stock.size(); i++) {
        if (stock_ids[i] != folded_ids[i]) continue;  // a near tie the rounding broke the other way
        EXPECT_NEAR(stock[i], folded[i], 1e-3F * (1.0F + std::fabs(stock[i])))
            << "d=" << d << " i=" << i;
        same++;
      }
      EXPECT_GE(same, static_cast<int>(stock.size() * 0.98)) << "d=" << d;
      auto* a_codes = dynamic_cast<faiss::IndexFlatCodes*>(stock_index->storage);
      auto* b_codes = dynamic_cast<faiss::IndexFlatCodes*>(index->storage);
      std::unique_ptr<faiss::FlatCodesDistanceComputer> a(a_codes->get_FlatCodesDistanceComputer());
      std::unique_ptr<faiss::FlatCodesDistanceComputer> b(b_codes->get_FlatCodesDistanceComputer());
      for (faiss::idx_t i = 0; i < kRows; i += 97) {
        for (faiss::idx_t j = 1; j < kRows; j += 131) {
          const float x = a->symmetric_dis(i, j);
          EXPECT_NEAR(x, b->symmetric_dis(i, j), 1e-4F * (1.0F + std::fabs(x)))
              << "d=" << d << " i=" << i;
        }
      }
    }
}

// Under an IDMap, as tenann wraps an index that carries row ids, the HNSW inside is folded.
TEST(SqFoldTest, FoldsThroughAnIdMap) {
  if (!CpuHasAvx2()) GTEST_SKIP() << "the fold needs AVX2 and FMA";
  const int d = 64;
  const auto rows = RandomRows(kRows, d, 3);
  auto* hnsw =
      new faiss::IndexHNSWSQ(d, faiss::ScalarQuantizer::QT_8bit, 16, faiss::METRIC_INNER_PRODUCT);
  faiss::IndexIDMap map(hnsw);
  map.own_fields = true;
  std::vector<faiss::idx_t> ids(kRows);
  for (int i = 0; i < kRows; i++) {
    ids[i] = 1000 + i;
  }
  map.train(kRows, rows.data());
  map.add_with_ids(kRows, rows.data(), ids.data());
  const faiss::Index* before = hnsw->storage;
  FoldSqStorage(&map);
  EXPECT_NE(before, hnsw->storage);
}

// Only QT_8bit and QT_4bit codes under inner product or L2, in a width the kernels step through and
// (for the int16 kernels of SQ4) with dimension weights alike, are folded.
TEST(SqFoldTest, LeavesOtherIndexesAlone) {
  const auto rows = RandomRows(kRows, 40, 5);
  const auto rows32 = RandomRows(kRows, 32, 5);
  std::vector<std::unique_ptr<faiss::IndexHNSWSQ>> untouched;
  untouched.push_back(
      BuildSq8(32, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit_uniform, rows32));
  untouched.push_back(BuildSq8(32, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_4bit,
                               DominantRows(kRows, 32, 5)));
  untouched.push_back(BuildSq8(48, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_4bit,
                               RandomRows(kRows, 48, 5)));
  auto huge = RandomRows(kRows, 32, 5);
  for (auto& v : huge) v *= 1e30F;
  untouched.push_back(BuildSq8(32, faiss::METRIC_L2, faiss::ScalarQuantizer::QT_8bit, huge));
  untouched.push_back(
      BuildSq8(40, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit, rows));
  for (auto& index : untouched) {
    const faiss::Index* before = index->storage;
    FoldSqStorage(index.get());
    EXPECT_EQ(before, index->storage);
  }
  FoldSqStorage(nullptr);
}

// A folded index is written as the plain SQ8 index it replaced: a reader without the fold reads it
// as before.
TEST(SqFoldTest, FoldedIndexWritesAsPlainSq8) {
  if (!CpuHasAvx2()) GTEST_SKIP() << "the fold needs AVX2 and FMA";
  const int d = 32;
  const auto rows = RandomRows(kRows, d, 9);
  const auto queries = RandomRows(kQueries, d, 13);
  auto stock = BuildSq8(d, faiss::METRIC_INNER_PRODUCT, faiss::ScalarQuantizer::QT_8bit, rows);
  faiss::VectorIOWriter stock_bytes;
  faiss::write_index(stock.get(), &stock_bytes);

  FoldSqStorage(stock.get());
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
