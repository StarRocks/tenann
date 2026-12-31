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

// HNSW over RaBitQ codes: what is built and written, that a read gives back the same index, and
// that the candidates are good enough for a caller that re-ranks them on the original vectors.

#include <functional>

#include "test/index/rabitq_test_util.h"

namespace tenann {

using namespace rabitq_test;

class HnswRaBitQTest : public ::testing::TestWithParam<std::tuple<int, bool>> {};

TEST_P(HnswRaBitQTest, BuildWriteReadSearch) {
  const Variant& v = kVariants[std::get<0>(GetParam())];
  const bool custom_ids = std::get<1>(GetParam());
  const auto meta = HnswMeta(v);
  const auto d = MakeDataset(v.normed);
  TempPath path(std::string("hnsw_") + v.name);
  auto built = Build(meta, d, custom_ids, path.str());

  // What was built: the float graph over RaBitQ codes of the rotated rows.
  auto* raw = static_cast<faiss::Index*>(built->index_raw());
  auto [id_map, transform, hnsw] = faiss_util::UnpackHnsw(raw);
  EXPECT_EQ(id_map != nullptr, custom_ids);
  ASSERT_NE(transform, nullptr);
  const bool normalizes = v.metric == MetricType::kCosineSimilarity && !v.normed;
  ASSERT_EQ(transform->chain.size(), normalizes ? 2u : 1u);
  if (normalizes) {
    EXPECT_NE(dynamic_cast<const faiss::NormalizationTransform*>(transform->chain[0]), nullptr);
  }
  const auto* rotation = dynamic_cast<const faiss::BlockHadamardRotation*>(transform->chain.back());
  ASSERT_NE(rotation, nullptr);
  EXPECT_EQ(rotation->d_in, kDim);
  EXPECT_EQ(rotation->d_out, kPadded);
  EXPECT_EQ(rotation->seed, rabitq::kRotationSeed);
  EXPECT_EQ(transform->d, kDim);
  EXPECT_EQ(typeid(*hnsw), typeid(faiss::IndexHNSW));
  EXPECT_EQ(hnsw->d, kPadded);
  EXPECT_EQ(hnsw->ntotal, kRows);
  const auto* storage = dynamic_cast<const faiss::IndexRaBitQ*>(hnsw->storage);
  ASSERT_NE(storage, nullptr);
  EXPECT_EQ(storage->code_size, kCodeSize);
  EXPECT_EQ(storage->rabitq.nb_bits, 1u);
  EXPECT_EQ(storage->qb, kRaBitQQueryBits);
  EXPECT_EQ(storage->ntotal, kRows);
  EXPECT_EQ(storage->center.size(), static_cast<size_t>(kPadded));
  EXPECT_TRUE(raw->is_trained);

  // Read back, the index answers exactly as the one built.
  auto in_memory = SearchAll(SearcherOn(meta, built).get(), d, kK * kKFactor);
  auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
  searcher->ReadIndex(path.str());
  auto read_back = SearchAll(searcher.get(), d, kK * kKFactor);
  EXPECT_EQ(in_memory, read_back);

  // The graph search loses next to nothing against scanning every code.
  const double recall = RerankRecall(read_back, d, v.metric, custom_ids);
  EXPECT_GE(recall, ReferenceRecall(d, v, /*ivf=*/false) - 0.03) << v.name;
  EXPECT_GE(recall, 0.5) << v.name;
  if (v.metric == MetricType::kCosineSimilarity) {
    for (size_t i = 0; i < read_back.ids.size(); i++) {
      if (read_back.ids[i] < 0) continue;
      EXPECT_GE(read_back.scores[i], -1.0f);
      EXPECT_LE(read_back.scores[i], 1.0f);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Variants, HnswRaBitQTest,
                         ::testing::Combine(::testing::Range(0, 5), ::testing::Bool()));

TEST(HnswRaBitQTest, RowsAfterTheFirstFlushAreRefused) {
  const auto meta = HnswMeta(kVariants[0]);
  const auto d = MakeDataset(false);
  TempPath path("hnsw_add_after_flush");
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->EnableCustomRowId().Open(path.str());
  builder->Add({View(d.base.data(), 1000)}, d.ids.data()).Flush();
  auto* raw = static_cast<faiss::Index*>(builder->index_ref()->index_raw());
  EXPECT_EQ(raw->ntotal, 1000);

  EXPECT_THROW(builder->Add({View(d.base.data() + 1000 * kDim, 200)}, d.ids.data() + 1000), Error);
  std::vector<uint8_t> nulls(200, 0);
  EXPECT_THROW(
      builder->Add({View(d.base.data() + 1000 * kDim, 200)}, d.ids.data() + 1000, nulls.data()),
      Error);
  EXPECT_EQ(raw->ntotal, 1000);
  // The index is unchanged and can still be written.
  EXPECT_NO_THROW(builder->Flush());
  builder->Close();
  auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
  searcher->ReadIndex(path.str());
  std::vector<int64_t> ids(kK);
  searcher->AnnSearch(Query(d, 0), kK, ids.data());
  EXPECT_GE(ids[0], kIdBase);

  // Without custom row ids too.
  TempPath plain_path("hnsw_add_after_flush_plain");
  auto plain = IndexFactory::CreateBuilderFromMeta(meta);
  plain->Open(plain_path.str()).Add({View(d.base.data(), 1000)}).Flush();
  EXPECT_THROW(plain->Add({View(d.base.data(), 10)}), Error);
  plain->Close();
}

TEST(HnswRaBitQTest, AnEmptyIndexIsWrittenReadAndSearched) {
  for (const auto& v : kVariants) {
    const auto meta = HnswMeta(v);
    TempPath path(std::string("hnsw_empty_") + v.name);
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->EnableCustomRowId().Open(path.str()).Flush().Close();

    auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
    searcher->ReadIndex(path.str());
    auto [id_map, transform, hnsw] =
        faiss_util::UnpackHnsw(static_cast<faiss::Index*>(searcher->index_ref()->index_raw()));
    ASSERT_NE(id_map, nullptr);
    ASSERT_NE(transform, nullptr);
    EXPECT_NE(dynamic_cast<const faiss::BlockHadamardRotation*>(transform->chain.back()), nullptr);
    EXPECT_NE(dynamic_cast<const faiss::IndexRaBitQ*>(hnsw->storage), nullptr);
    EXPECT_EQ(hnsw->ntotal, 0);
    EXPECT_FALSE(id_map->is_trained || transform->is_trained || hnsw->is_trained ||
                 hnsw->storage->is_trained);

    const auto d = MakeDataset(v.normed, 10);
    std::vector<int64_t> ids(kK, 7);
    std::vector<float> scores(kK);
    searcher->AnnSearch(Query(d, 0), kK, ids.data(), reinterpret_cast<uint8_t*>(scores.data()));
    EXPECT_EQ(ids, std::vector<int64_t>(kK, -1)) << v.name;
  }
}

TEST(HnswRaBitQTest, TheCentreIgnoresNonFiniteRows) {
  const auto meta = HnswMeta(kVariants[0]);
  auto d = MakeDataset(false);
  d.base[5 * kDim + 3] = NAN;
  d.base[6 * kDim] = std::numeric_limits<float>::infinity();
  TempPath path("hnsw_non_finite");
  auto built = Build(meta, d, true, path.str());
  auto [_, transform, hnsw] =
      faiss_util::UnpackHnsw(static_cast<faiss::Index*>(built->index_raw()));
  const auto* storage = dynamic_cast<const faiss::IndexRaBitQ*>(hnsw->storage);
  ASSERT_NE(storage, nullptr);

  std::vector<float> mean;
  EXPECT_EQ(rabitq::FiniteMean(kRows, kDim, d.base.data(), &mean), static_cast<size_t>(kRows - 2));
  std::vector<float> expected(kPadded);
  rabitq::MakeRotation(kDim, 1)->apply_noalloc(1, mean.data(), expected.data());
  ASSERT_EQ(storage->center.size(), expected.size());
  for (int j = 0; j < kPadded; j++) {
    ASSERT_TRUE(std::isfinite(storage->center[j]));
    EXPECT_NEAR(storage->center[j], expected[j], 1e-5f);
  }
  // Two rows are garbage; the others are found as well as without them.
  auto results = SearchAll(SearcherOn(meta, built).get(), d, kK * kKFactor);
  const auto clean = MakeDataset(false);
  TempPath clean_path("hnsw_non_finite_clean");
  auto clean_results = SearchAll(SearcherOn(meta, Build(meta, clean, true, clean_path.str())).get(),
                                 clean, kK * kKFactor);
  EXPECT_GE(RerankRecall(results, d, MetricType::kL2Distance, true),
            RerankRecall(clean_results, clean, MetricType::kL2Distance, true) - 0.03);
}

// The codes of rows less than 3e-4 away from the mean are as good as any other's.
TEST(HnswRaBitQTest, SmallRowsAreFoundAsWell) {
  for (const Variant& v : {kVariants[0], kVariants[1]}) {
    const auto meta = HnswMeta(v);
    const auto d = MakeDataset(false);
    const auto small = Scaled(d, 1e-6f);
    TempPath path("hnsw_scale"), small_path("hnsw_scale_small");
    auto results = SearchAll(SearcherOn(meta, Build(meta, d, true, path.str())).get(), d, kK * 3);
    auto small_results = SearchAll(
        SearcherOn(meta, Build(meta, small, true, small_path.str())).get(), small, kK * 3);
    EXPECT_GE(RerankRecall(small_results, small, v.metric, true),
              RerankRecall(results, d, v.metric, true) - 0.03)
        << v.name;
  }
}

// A PiPNN graph is as good under RaBitQ codes as one built by insertion. By inner product these
// rows fall apart into groups, and PiPNN leaves them to insertion.
TEST(HnswRaBitQTest, TheGraphCanComeFromPipnn) {
  for (const Variant& v : kVariants) {
    if (v.metric == MetricType::kInnerProduct) continue;
    SCOPED_TRACE(v.name);
    const auto d = MakeDataset(v.normed, 6000);
    auto meta = HnswMeta(v);
    TempPath path(std::string("hnsw_insertion_") + v.name);
    const auto inserted =
        SearchAll(SearcherOn(meta, Build(meta, d, true, path.str())).get(), d, kK * kKFactor);

    auto pipnn_meta = meta;
    pipnn_meta.index_writer_options()["pipnn_fanout"] = 48;
    pipnn_meta.index_writer_options()["pipnn_candidates"] = 48;
    TempPath pipnn_path(std::string("hnsw_pipnn_") + v.name);
    auto builder = IndexFactory::CreateBuilderFromMeta(pipnn_meta);
    builder->EnableCustomRowId().Open(pipnn_path.str());
    builder->Add({View(d.base.data(), 6000)}, d.ids.data()).Flush();
    const auto info = builder->graph_build_info();
    builder->Close();
    if (info.pipnn_skip == GraphBuildInfo::PipnnSkip::kCpu)
      GTEST_SKIP() << "NOT TESTED: no PiPNN on this CPU";
    EXPECT_EQ(info.method, GraphBuildInfo::Method::kPipnn) << info.ToString();
    auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
    searcher->ReadIndex(pipnn_path.str());
    EXPECT_GE(RerankRecall(SearchAll(searcher.get(), d, kK * kKFactor), d, v.metric, true),
              RerankRecall(inserted, d, v.metric, true) - 0.03);
  }
}

TEST(HnswRaBitQTest, TheLengthOfAnInnerProductQueryDoesNotMatter) {
  auto meta = HnswMeta(kVariants[1]);
  for (int bits : {1, 4}) {
    SCOPED_TRACE(bits);
    meta.index_params()["rabitq_nbits"] = bits;
    ExpectSameResultsAtAnyQueryLength(meta, Shifted(MakeDataset(false), 5.0f), 0.95);
    ExpectSameResultsAtAnyQueryLength(meta, Centred(MakeDataset(false)), 0.85);
  }
}

TEST(HnswRaBitQTest, OneVeryLongRowDoesNotSpoilTheOthers) {
  ExpectOneVeryLongRowDoesNoHarm(HnswMeta(kVariants[0]), MetricType::kL2Distance, 0.05);
  // By inner product such a row is a neighbour of half the others in the graph, which costs an
  // HNSW over the float rows as much: 0.08 on average.
  ExpectOneVeryLongRowDoesNoHarm(HnswMeta(kVariants[1]), MetricType::kInnerProduct, 0.15);
}

TEST(HnswRaBitQTest, OnlyFiniteRowsAreFound) {
  for (const Variant& v : kVariants) {
    for (int bits : {1, 4}) {
      SCOPED_TRACE(std::string(v.name) + ", bits " + std::to_string(bits));
      auto meta = HnswMeta(v);
      meta.index_params()["rabitq_nbits"] = bits;
      // The graph links to these rows as well, which costs an HNSW over the float rows as much.
      ExpectOnlyFiniteRowsAreFound(meta, v, 0.1);
    }
  }
}

TEST(HnswRaBitQTest, ConcurrentSearchesAgree) {
  for (int variant : {1, 2}) {
    for (int bits : {1, 4}) {
      auto meta = HnswMeta(kVariants[variant]);
      meta.index_params()["rabitq_nbits"] = bits;
      ExpectConcurrentSearchesAgree(meta);
    }
  }
}

// faiss searches with these fields as they come from the file.
TEST(HnswRaBitQTest, CorruptCodesAreRefused) {
  const auto meta = HnswMeta(kVariants[0]);
  const auto d = MakeDataset(false, 500);
  auto expect_refused = [&](const std::function<void(faiss::IndexRaBitQ*)>& corrupt) {
    TempPath path("hnsw_corrupt");
    auto built = Build(meta, d, false, path.str());
    auto* transform = static_cast<faiss::IndexPreTransform*>(built->index_raw());
    auto* hnsw = dynamic_cast<faiss::IndexHNSW*>(transform->index);
    corrupt(dynamic_cast<faiss::IndexRaBitQ*>(hnsw->storage));
    EXPECT_THROW(SearcherOn(meta, built), Error);
  };
  expect_refused([](auto* s) { s->rabitq.metric_type = faiss::METRIC_INNER_PRODUCT; });
  expect_refused([](auto* s) { s->rabitq.metric_type = faiss::METRIC_Lp; });
  expect_refused([](auto* s) { s->rabitq.code_size += 8; });
  expect_refused([](auto* s) { s->code_size += 8; });
  expect_refused([](auto* s) { s->codes.resize(s->codes.size() - 1); });
  expect_refused([](auto* s) { s->center.resize(3); });
  expect_refused([](auto* s) { s->rabitq.nb_bits = 0; });
  // Codes that faiss would take, of more bits than are supported.
  expect_refused([](auto* s) {
    s->rabitq.nb_bits = kMaxRaBitQBits + 1;
    s->rabitq.code_size = s->rabitq.compute_code_size(s->d, s->rabitq.nb_bits);
    s->code_size = s->rabitq.code_size;
    s->codes.resize(s->ntotal * s->code_size);
  });
}

// Wherever Flush() runs out of memory, on a thread that encodes rows too, it ends in an exception.
TEST(HnswRaBitQTest, NoMemoryEndsInAnException) {
  auto meta = HnswMeta(kVariants[2]);
  ExpectNoMemoryThrows(meta);
  meta.index_params()["rabitq_nbits"] = 4;
  ExpectNoMemoryThrows(meta);
}

// With more bits the index alone finds more, up to nearly all the rows.
TEST(HnswRaBitQTest, MoreBitsFindMoreWithoutReranking) {
  for (const Variant& v : kVariants) {
    const auto d = MakeDataset(v.normed);
    double last = 0;
    for (int bits : {1, 2, 3, 4, 6, 8}) {
      SCOPED_TRACE(std::string(v.name) + ", bits " + std::to_string(bits));
      auto meta = HnswMeta(v);
      meta.index_params()["rabitq_nbits"] = bits;
      TempPath path("hnsw_bits_" + std::to_string(bits) + v.name);
      auto built = Build(meta, d, true, path.str());
      auto [_, transform, hnsw] =
          faiss_util::UnpackHnsw(static_cast<faiss::Index*>(built->index_raw()));
      EXPECT_EQ(dynamic_cast<const faiss::IndexRaBitQ*>(hnsw->storage)->code_size, CodeSize(bits));

      const auto results = SearchAll(SearcherOn(meta, built).get(), d, kK);
      auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
      searcher->ReadIndex(path.str());
      EXPECT_EQ(results, SearchAll(searcher.get(), d, kK));
      const double recall = RerankRecall(results, d, v.metric, true);
      EXPECT_GE(recall, last - 0.02);
      last = std::max(last, recall);
    }
    EXPECT_GE(last, 0.97) << v.name;
  }
}

TEST(HnswRaBitQTest, FiltersAndRangesHoldWithMoreBits) {
  // Not by inner product of rows of any length: the graph leaves too many of the rows that pass the
  // filter out of reach. The cosine over an inner-product index takes the same path.
  for (const Variant& v : {kVariants[0], kVariants[2], kVariants[3]}) {
    SCOPED_TRACE(v.name);
    auto meta = HnswMeta(v);
    meta.index_params()["rabitq_nbits"] = 8;
    meta.search_params()["efSearch"] = 400;
    ExpectFiltersAndRangesHold(meta, v);
  }
}

TEST(HnswRaBitQTest, BitsOutsideOneToEightAreRefused) {
  auto meta = HnswMeta(kVariants[0]);
  for (int bits : {-1, 0, 9, 256}) {
    meta.index_params()["rabitq_nbits"] = bits;
    EXPECT_THROW({ FaissHnswIndexBuilder builder(meta); }, Error) << bits;
  }
}

TEST(HnswRaBitQTest, NeedsNoTrainingRows) {
  FaissHnswIndexBuilder builder(HnswMeta(kVariants[0]));
  EXPECT_EQ(builder.GetMinTrainRows(), 0u);
}

TEST(HnswRaBitQTest, TheMemoryEstimateCoversCodesCentreAndRotation) {
  const auto d = MakeDataset(false);
  TempPath path("hnsw_memory");
  auto built = Build(HnswMeta(kVariants[0]), d, true, path.str());
  const size_t codes = static_cast<size_t>(kRows) * kCodeSize;
  const size_t centre = kPadded * sizeof(float);
  const size_t signs = 3 * kPadded * sizeof(float);
  const size_t ids = kRows * sizeof(int64_t);
  EXPECT_GE(built->EstimateMemoryUsage(), codes + centre + signs + ids);
  // Far below what the float rows would take.
  EXPECT_LT(built->EstimateMemoryUsage(), static_cast<size_t>(kRows) * kDim * sizeof(float));
}

TEST(HnswRaBitQTest, CodesAreReadIntoTheReadersMemory) {
  const auto meta = HnswMeta(kVariants[0]);
  const auto d = MakeDataset(false);
  TempPath path("hnsw_reader_memory");
  Build(meta, d, true, path.str());

  auto declining = std::make_shared<MemoryFileReader>(path.str(), false);
  auto plain = ReadWith(meta, path.str(), declining);
  auto supplying = std::make_shared<MemoryFileReader>(path.str(), true);
  auto supplied = ReadWith(meta, path.str(), supplying);
  // faiss asked for the codes array, and the index built on the supplied block is the same.
  const size_t codes = static_cast<size_t>(kRows) * kCodeSize;
  EXPECT_NE(std::find(supplying->requested.begin(), supplying->requested.end(), codes),
            supplying->requested.end());
  EXPECT_EQ(SearchAll(SearcherOn(meta, plain).get(), d, kK * kKFactor),
            SearchAll(SearcherOn(meta, supplied).get(), d, kK * kKFactor));
}

TEST(HnswRaBitQTest, FiltersAndRangeSearchWork) {
  const auto meta = HnswMeta(kVariants[0]);
  const auto d = MakeDataset(false);
  TempPath path("hnsw_filter_range");
  auto searcher = SearcherOn(meta, Build(meta, d, true, path.str()));

  // Only the first half of the rows' ids may come back.
  const int64_t limit = kIdBase + kIdStep * (kRows / 2);
  RangeIdFilter filter(kIdBase, limit);
  auto filtered = SearchAll(searcher.get(), d, kK * kKFactor, &filter);
  for (int64_t id : filtered.ids) {
    if (id >= 0) EXPECT_LT(id, limit);
  }

  // A range search inside the distance of the 10th candidate returns rows within it, ascending.
  std::vector<int64_t> ids(kK);
  std::vector<float> dist(kK);
  searcher->AnnSearch(Query(d, 0), kK, ids.data(), reinterpret_cast<uint8_t*>(dist.data()));
  std::vector<int64_t> range_ids;
  std::vector<float> range_dist;
  searcher->RangeSearch(Query(d, 0), dist[kK - 1], -1, AnnSearcher::kAscending, &range_ids,
                        &range_dist);
  EXPECT_FALSE(range_ids.empty());
  EXPECT_TRUE(std::is_sorted(range_dist.begin(), range_dist.end()));
  for (float x : range_dist) EXPECT_LE(x, dist[kK - 1]);
}

}  // namespace tenann
