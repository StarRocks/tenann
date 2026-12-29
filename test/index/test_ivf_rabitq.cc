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

// IVF-RaBitQ: what is built and written, that every way of reading it gives back the same index,
// and that the candidates are good enough for a caller that re-ranks them on the original vectors.

#include <unistd.h>

#include <fstream>
#include <iterator>

#include "faiss/index_io.h"
#include "tenann/index/internal/parallel_flat.h"
#include "test/index/rabitq_test_util.h"

namespace tenann {

using namespace rabitq_test;

namespace {

IndexMeta IvfMeta(const Variant& v) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.SetIndexType(IndexType::kFaissIvfRaBitQ);
  meta.common_params()["dim"] = kDim;
  meta.common_params()["metric_type"] = v.metric;
  meta.common_params()["is_vector_normed"] = v.normed;
  meta.index_params()["nlist"] = kNlist;
  meta.search_params()["nprobe"] = 8;
  meta.index_writer_options()["cosine_backend"] = v.cosine_backend;
  return meta;
}

}  // namespace

class IvfRaBitQTest : public ::testing::TestWithParam<std::tuple<int, bool>> {};

TEST_P(IvfRaBitQTest, BuildWriteReadSearch) {
  const Variant& v = kVariants[std::get<0>(GetParam())];
  const bool custom_ids = std::get<1>(GetParam());
  const auto meta = IvfMeta(v);
  const auto d = MakeDataset(v.normed);
  TempPath path(std::string("ivf_") + v.name);
  auto built = Build(meta, d, custom_ids, path.str());

  auto [transform, ivf] =
      faiss_util::CheckAndUnpackIvfRaBitQ(static_cast<faiss::Index*>(built->index_raw()));
  const bool normalizes = v.metric == MetricType::kCosineSimilarity && !v.normed;
  ASSERT_EQ(transform->chain.size(), normalizes ? 2u : 1u);
  const auto* rotation = dynamic_cast<const faiss::BlockHadamardRotation*>(transform->chain.back());
  ASSERT_NE(rotation, nullptr);
  EXPECT_EQ(rotation->d_out, kPadded);
  EXPECT_EQ(transform->d, kDim);
  EXPECT_EQ(ivf->d, kPadded);
  EXPECT_EQ(ivf->nlist, static_cast<size_t>(kNlist));
  EXPECT_EQ(ivf->code_size, kCodeSize);
  EXPECT_EQ(ivf->qb, kRaBitQQueryBits);
  EXPECT_TRUE(ivf->by_residual);
  EXPECT_EQ(ivf->quantizer->ntotal, kNlist);
  EXPECT_EQ(ivf->quantizer->d, kPadded);
  // The assignment of the rows runs on every thread; the results are the same without it.
  EXPECT_NE(dynamic_cast<const ParallelSearchFlat*>(ivf->quantizer), nullptr);
  EXPECT_EQ(ivf->ntotal, kRows);
  EXPECT_TRUE(transform->is_trained);

  // Every way of reading it answers exactly as the index built.
  auto in_memory = SearchAll(SearcherOn(meta, built).get(), d, kK * kKFactor);
  auto whole = ReadWith(meta, path.str(), nullptr);
  EXPECT_EQ(in_memory, SearchAll(SearcherOn(meta, whole).get(), d, kK * kKFactor));
  auto by_list_meta = meta;
  by_list_meta.index_reader_options()["cache_index_block"] = true;
  auto by_list = ReadWith(by_list_meta, path.str(), nullptr);
  EXPECT_EQ(in_memory, SearchAll(SearcherOn(by_list_meta, by_list).get(), d, kK * kKFactor));
  auto remote =
      ReadWith(by_list_meta, path.str(), std::make_shared<MemoryFileReader>(path.str(), false));
  EXPECT_EQ(in_memory, SearchAll(SearcherOn(by_list_meta, remote).get(), d, kK * kKFactor));

  EXPECT_GE(RerankRecall(in_memory, d, v.metric, custom_ids), 0.5) << v.name;
  // Probing every list, the codes find what faiss' own IVF-RaBitQ finds.
  auto all_lists = meta;
  all_lists.search_params()["nprobe"] = kNlist;
  const double recall_all = RerankRecall(
      SearchAll(SearcherOn(all_lists, whole).get(), d, kK * kKFactor), d, v.metric, custom_ids);
  const double reference = ReferenceRecall(d, v, /*ivf=*/true);
  if (v.metric == MetricType::kInnerProduct) {
    // faiss encodes against unit centroids, far from these rows; ours are brought near them.
    EXPECT_GT(recall_all, reference + 0.03) << v.name;
  } else {
    EXPECT_NEAR(recall_all, reference, 0.03) << v.name;
  }
}

INSTANTIATE_TEST_SUITE_P(Variants, IvfRaBitQTest,
                         ::testing::Combine(::testing::Range(0, 5), ::testing::Bool()));

TEST(IvfRaBitQTest, RowsAfterTheFirstFlushJoinTheirLists) {
  const auto meta = IvfMeta(kVariants[0]);
  const auto d = MakeDataset(false);
  TempPath path("ivf_add_after_flush");
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->EnableCustomRowId().Open(path.str());
  builder->Add({View(d.base.data(), 3000)}, d.ids.data()).Flush();
  builder->Add({View(d.base.data() + 3000 * kDim, 1000)}, d.ids.data() + 3000).Flush();
  auto* raw = static_cast<faiss::Index*>(builder->index_ref()->index_raw());
  EXPECT_EQ(raw->ntotal, kRows);
  builder->Close();

  // The late rows are found by their own vectors.
  auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
  searcher->ReadIndex(path.str());
  int found = 0;
  std::vector<int64_t> ids(kK * kKFactor);
  for (int i = 3000; i < 3100; i++) {
    PrimitiveSeqView q{.data = reinterpret_cast<const uint8_t*>(d.base.data() + i * kDim),
                       .size = static_cast<uint32_t>(kDim),
                       .elem_type = PrimitiveType::kFloatType};
    searcher->AnnSearch(q, ids.size(), ids.data());
    found += std::count(ids.begin(), ids.end(), d.ids[i]);
  }
  EXPECT_GE(found, 95);
}

TEST(IvfRaBitQTest, AnEmptyIndexIsWrittenReadAndSearched) {
  for (const auto& v : kVariants) {
    auto meta = IvfMeta(v);
    TempPath path(std::string("ivf_empty_") + v.name);
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->Open(path.str()).Flush().Close();
    const auto d = MakeDataset(v.normed, 10);
    for (bool by_list : {false, true}) {
      meta.index_reader_options()["cache_index_block"] = by_list;
      auto searcher = SearcherOn(meta, ReadWith(meta, path.str(), nullptr));
      std::vector<int64_t> ids(kK, 7);
      std::vector<float> scores(kK);
      searcher->AnnSearch(Query(d, 0), kK, ids.data(), reinterpret_cast<uint8_t*>(scores.data()));
      EXPECT_EQ(ids, std::vector<int64_t>(kK, -1)) << v.name;
      std::vector<int64_t> range_ids;
      std::vector<float> range_dist;
      const bool ascending = v.metric == MetricType::kL2Distance;
      searcher->RangeSearch(Query(d, 0), ascending ? 1e9f : -1.0f, -1,
                            ascending ? AnnSearcher::kAscending : AnnSearcher::kDescending,
                            &range_ids, &range_dist);
      EXPECT_TRUE(range_ids.empty());
    }
  }
}

TEST(IvfRaBitQTest, TrainingSkipsNonFiniteRows) {
  const auto meta = IvfMeta(kVariants[0]);
  auto d = MakeDataset(false);
  for (int i = 0; i < 50; i++) d.base[i * 7 * kDim + i % kDim] = NAN;
  TempPath path("ivf_non_finite");
  auto built = Build(meta, d, true, path.str());
  auto [_, ivf] =
      faiss_util::CheckAndUnpackIvfRaBitQ(static_cast<faiss::Index*>(built->index_raw()));
  const auto* centroids = dynamic_cast<const faiss::IndexFlat*>(ivf->quantizer);
  ASSERT_NE(centroids, nullptr);
  for (size_t i = 0; i < static_cast<size_t>(kNlist) * kPadded; i++) {
    ASSERT_TRUE(std::isfinite(centroids->get_xb()[i])) << i;
  }
  EXPECT_EQ(ivf->ntotal, kRows);
}

// The codes of rows less than 3e-4 away from their centroid are as good as any other's.
TEST(IvfRaBitQTest, SmallRowsAreFoundAsWell) {
  for (const Variant& v : {kVariants[0], kVariants[1]}) {
    const auto meta = IvfMeta(v);
    const auto d = MakeDataset(false);
    const auto small = Scaled(d, 1e-6f);
    TempPath path("ivf_scale"), small_path("ivf_scale_small");
    auto results = SearchAll(SearcherOn(meta, Build(meta, d, true, path.str())).get(), d, kK * 3);
    auto small_results = SearchAll(
        SearcherOn(meta, Build(meta, small, true, small_path.str())).get(), small, kK * 3);
    EXPECT_GE(RerankRecall(small_results, small, v.metric, true),
              RerankRecall(results, d, v.metric, true) - 0.03)
        << v.name;
  }
}

// With more bits the index alone finds more, up to nearly all of what its lists hold, whichever way
// it is read.
TEST(IvfRaBitQTest, MoreBitsFindMoreWithoutReranking) {
  for (const Variant& v : kVariants) {
    const auto d = MakeDataset(v.normed);
    double last = 0;
    for (int bits : {1, 2, 3, 4, 6, 8}) {
      SCOPED_TRACE(std::string(v.name) + ", bits " + std::to_string(bits));
      auto meta = IvfMeta(v);
      meta.index_params()["rabitq_nbits"] = bits;
      meta.search_params()["nprobe"] = kNlist;
      TempPath path("ivf_bits_" + std::to_string(bits) + v.name);
      auto built = Build(meta, d, true, path.str());
      auto [_, ivf] =
          faiss_util::CheckAndUnpackIvfRaBitQ(static_cast<faiss::Index*>(built->index_raw()));
      // Sign bits and two factors, then the other bits, their two factors and the error bound.
      EXPECT_EQ(ivf->code_size,
                bits == 1 ? kCodeSize : kPadded * bits / 8 + 5 * sizeof(float));

      const auto results = SearchAll(SearcherOn(meta, built).get(), d, kK);
      EXPECT_EQ(results,
                SearchAll(SearcherOn(meta, ReadWith(meta, path.str(), nullptr)).get(), d, kK));
      auto by_list = meta;
      by_list.index_reader_options()["cache_index_block"] = true;
      auto remote =
          ReadWith(by_list, path.str(), std::make_shared<MemoryFileReader>(path.str(), false));
      EXPECT_EQ(results, SearchAll(SearcherOn(by_list, remote).get(), d, kK));

      const double recall = RerankRecall(results, d, v.metric, true);
      EXPECT_GE(recall, last - 0.01);
      last = std::max(last, recall);
    }
    EXPECT_GE(last, 0.97) << v.name;
  }
}

TEST(IvfRaBitQTest, SmallRowsAreFoundWithMoreBitsAsWell) {
  for (const Variant& v : {kVariants[0], kVariants[1]}) {
    auto meta = IvfMeta(v);
    meta.index_params()["rabitq_nbits"] = 4;
    const auto d = MakeDataset(false);
    TempPath path("ivf_bits_scale");
    const double recall = RerankRecall(
        SearchAll(SearcherOn(meta, Build(meta, d, true, path.str())).get(), d, kK), d, v.metric,
        true);
    for (float scale : {1e-3f, 1e-6f, 1e-9f}) {
      const auto small = Scaled(d, scale);
      const auto found =
          SearchAll(SearcherOn(meta, Build(meta, small, true, path.str())).get(), small, kK);
      EXPECT_GE(RerankRecall(found, small, v.metric, true), recall - 0.03) << v.name << scale;
    }
  }
}

TEST(IvfRaBitQTest, ASearchCanChooseTheBitsOfTheQuery) {
  for (int bits : {1, 4}) {
    auto meta = IvfMeta(kVariants[0]);
    meta.index_params()["rabitq_nbits"] = bits;
    const auto d = MakeDataset(false);
    TempPath path("ivf_query_bits");
    auto built = Build(meta, d, true, path.str());
    auto searcher = SearcherOn(meta, built);
    const auto by_default = SearchAll(searcher.get(), d, kK * kKFactor);
    double recall[9];
    for (int query_bits = 0; query_bits <= 8; query_bits++) {
      searcher->SetSearchParamItem("rabitq_query_bits", query_bits);
      const auto results = SearchAll(searcher.get(), d, kK * kKFactor);
      // With more bits a row, the estimates only choose the rows whose distance is computed in full.
      if (query_bits == kRaBitQQueryBits) EXPECT_EQ(results, by_default);
      if (bits == 1 && query_bits != kRaBitQQueryBits) EXPECT_FALSE(results == by_default);
      recall[query_bits] = RerankRecall(results, d, kVariants[0].metric, true);
      auto with_param = meta;
      with_param.search_params()["rabitq_query_bits"] = query_bits;
      EXPECT_EQ(results, SearchAll(SearcherOn(with_param, built).get(), d, kK * kKFactor));

      // A range search uses them too: with 1 bit a row the estimates are the scores.
      for (int q = 0; bits == 1 && q < kQueries; q++) {
        const auto* ids = results.ids.data() + q * kK * kKFactor;
        const auto* scores = results.scores.data() + q * kK * kKFactor;
        std::vector<int64_t> range_ids;
        std::vector<float> range_scores;
        searcher->RangeSearch(Query(d, q), scores[kK], -1, AnnSearcher::kAscending, &range_ids,
                              &range_scores);
        const auto within = std::lower_bound(scores, scores + kK, scores[kK]) - scores;
        ASSERT_EQ(range_ids, std::vector<int64_t>(ids, ids + within)) << query_bits;
        ASSERT_EQ(range_scores, std::vector<float>(scores, scores + within)) << query_bits;
      }
    }
    EXPECT_NEAR(recall[8], recall[0], 0.02);  // 0: the query as it is
    EXPECT_GE(recall[kRaBitQQueryBits], recall[0] - 0.05);

    for (int wrong : {-1, 9}) {
      EXPECT_THROW(searcher->SetSearchParamItem("rabitq_query_bits", wrong), Error);
    }
    searcher->SetSearchParamItem("rabitq_query_bits", kRaBitQQueryBits);
    EXPECT_EQ(by_default, SearchAll(searcher.get(), d, kK * kKFactor));
  }
}

// A row that the estimate by one bit wrongly put out of the range, or among filtered rows, would be
// missing here.
TEST(IvfRaBitQTest, FiltersAndRangesHoldWithMoreBits) {
  for (const Variant& v : {kVariants[0], kVariants[2], kVariants[3]}) {
    SCOPED_TRACE(v.name);
    auto meta = IvfMeta(v);
    meta.index_params()["rabitq_nbits"] = 8;
    meta.search_params()["nprobe"] = kNlist;
    const auto d = MakeDataset(false);
    TempPath path("ivf_bits_range");
    auto searcher = SearcherOn(meta, Build(meta, d, true, path.str()));
    const int64_t limit = kIdBase + kIdStep * (kRows / 4);
    RangeIdFilter filter(kIdBase, limit);
    const bool l2 = v.metric == MetricType::kL2Distance;
    double found = 0, wanted = 0;
    for (int q = 0; q < kQueries; q++) {
      std::vector<std::pair<double, int64_t>> exact(kRows / 4);
      for (int i = 0; i < kRows / 4; i++) {
        exact[i] = {Score(v.metric, d.queries.data() + q * kDim, d.base.data() + i * kDim),
                    d.ids[i]};
      }
      std::sort(exact.begin(), exact.end(), std::greater<>());
      // Between the 50th and the 51st row, so that the estimates' small errors seldom matter.
      const double middle = (exact[49].first + exact[50].first) / 2;
      std::vector<int64_t> ids;
      std::vector<float> scores;
      searcher->RangeSearch(Query(d, q), static_cast<float>(l2 ? -middle : middle), -1,
                            l2 ? AnnSearcher::kAscending : AnnSearcher::kDescending, &ids, &scores,
                            &filter);
      for (int64_t id : ids) EXPECT_LT(id, limit);
      for (int i = 0; i < 50; i++) found += std::count(ids.begin(), ids.end(), exact[i].second);
      wanted += 50;
    }
    EXPECT_GE(found / wanted, 0.97);
  }
}

// Asked for, e-means trains centroids that are as good as k-means'.
TEST(IvfRaBitQTest, CentroidsCanComeFromEmeans) {
  for (const Variant& v : kVariants) {
    SCOPED_TRACE(v.name);
    const auto d = MakeDataset(v.normed);
    double recall[2];
    for (int epochs : {0, 3}) {
      auto meta = IvfMeta(v);
      if (epochs > 0) meta.index_writer_options()["emeans_epochs"] = epochs;
      TempPath path(std::string("ivf_emeans_") + v.name);
      auto builder = IndexFactory::CreateBuilderFromMeta(meta);
      builder->EnableCustomRowId().Open(path.str());
      builder->Add({View(d.base.data(), kRows)}, d.ids.data()).Flush();
      EXPECT_EQ(builder->centroid_training_stats().trainer,
                epochs > 0 ? CentroidTrainer::kEMeans : CentroidTrainer::kKMeans);
      auto results = SearchAll(SearcherOn(meta, builder->index_ref()).get(), d, kK * kKFactor);
      builder->Close();
      recall[epochs > 0] = RerankRecall(results, d, v.metric, true);
    }
    EXPECT_GE(recall[1], recall[0] - 0.05);
  }
}

TEST(IvfRaBitQTest, TheLengthOfAnInnerProductQueryDoesNotMatter) {
  const auto meta = IvfMeta(kVariants[1]);
  ExpectSameResultsAtAnyQueryLength(meta, Shifted(MakeDataset(false), 5.0f), 0.95);
  ExpectSameResultsAtAnyQueryLength(meta, Centred(MakeDataset(false)), 0.85);
}

TEST(IvfRaBitQTest, OnlyFiniteRowsAreFound) {
  for (const Variant& v : kVariants) {
    SCOPED_TRACE(v.name);
    ExpectOnlyFiniteRowsAreFound(IvfMeta(v), v);
  }
}

// By inner product the centroids are brought to the length of the rows, not of the longest one.
TEST(IvfRaBitQTest, OneVeryLongRowDoesNotSpoilTheOthers) {
  for (const Variant& v : {kVariants[0], kVariants[1]}) {
    SCOPED_TRACE(v.name);
    ExpectOneVeryLongRowDoesNoHarm(IvfMeta(v), v.metric, 0.05);
  }
}

// Most rows next to nothing: the centroids have to suit the rows that are not.
TEST(IvfRaBitQTest, ManyTinyRowsDoNotSpoilTheOthers) {
  const auto clean = MakeDataset(false);
  auto d = clean;
  for (int i = 0; i < kRows; i++) {
    if (i % 5 < 3) {
      for (int j = 0; j < kDim; j++) d.base[i * kDim + j] *= 1e-6f;
    }
  }
  const auto meta = IvfMeta(kVariants[1]);
  TempPath path("ivf_tiny_rows");
  const auto results =
      SearchAll(SearcherOn(meta, Build(meta, d, true, path.str())).get(), d, kK * kKFactor);
  EXPECT_GE(RerankRecall(results, d, MetricType::kInnerProduct, true), 0.9);
}

// The padding is in the file: a later version may choose another one.
TEST(IvfRaBitQTest, AFileMayPadToAnotherDimension) {
  const auto d = MakeDataset(false);
  auto rotation = std::make_unique<faiss::BlockHadamardRotation>(kDim, 640, rabitq::kRotationSeed);
  auto ivf = std::make_unique<faiss::IndexIVFRaBitQ>(new faiss::IndexFlatL2(640), 640, kNlist,
                                                     faiss::METRIC_L2, true, 1);
  ivf->own_fields = true;
  ivf->qb = kRaBitQQueryBits;
  faiss::IndexPreTransform index(rotation.release(), ivf.release());
  index.own_fields = true;
  index.train(kRows, d.base.data());
  index.add(kRows, d.base.data());
  TempPath path("ivf_other_padding");
  faiss::write_index(&index, path.str().c_str());

  auto meta = IvfMeta(kVariants[0]);
  for (bool by_list : {false, true}) {
    meta.index_reader_options()["cache_index_block"] = by_list;
    const auto results =
        SearchAll(SearcherOn(meta, ReadWith(meta, path.str(), nullptr)).get(), d, kK * kKFactor);
    EXPECT_GE(RerankRecall(results, d, MetricType::kL2Distance, false),
              ReferenceRecall(d, kVariants[0], /*ivf=*/true) - 0.05)
        << by_list;
  }
}

TEST(IvfRaBitQTest, ConcurrentSearchesAgree) {
  for (bool by_list : {false, true}) {
    auto meta = IvfMeta(kVariants[1]);
    meta.index_reader_options()["cache_index_block"] = by_list;
    ExpectConcurrentSearchesAgree(meta);
  }
}

// Read by list, the lists are read long after the file was opened: one that ends too early has to
// be refused then.
TEST(IvfRaBitQTest, ATruncatedFileIsRefused) {
  auto meta = IvfMeta(kVariants[0]);
  const auto d = MakeDataset(false);
  TempPath path("ivf_truncated");
  Build(meta, d, true, path.str());
  FILE* f = fopen(path.str().c_str(), "rb");
  fseek(f, 0, SEEK_END);
  long size = ftell(f);
  fclose(f);
  for (long cut : {1, 100, 1500, 6000}) {
    size -= cut;
    ASSERT_EQ(truncate(path.str().c_str(), size), 0);
    for (bool by_list : {false, true}) {
      meta.index_reader_options()["cache_index_block"] = by_list;
      EXPECT_ANY_THROW(ReadWith(meta, path.str(), nullptr)) << cut << by_list;
      EXPECT_ANY_THROW(
          ReadWith(meta, path.str(), std::make_shared<MemoryFileReader>(path.str(), false)))
          << cut << by_list;
    }
  }
}

// faiss searches with these fields as they come from the file.
TEST(IvfRaBitQTest, CorruptCodesAreRefused) {
  auto meta = IvfMeta(kVariants[0]);
  const auto d = MakeDataset(false);
  TempPath path("ivf_corrupt"), corrupt_path("ivf_corrupt_written");
  auto built = Build(meta, d, true, path.str());
  auto* transform = static_cast<faiss::IndexPreTransform*>(built->index_raw());
  auto* ivf = dynamic_cast<faiss::IndexIVFRaBitQ*>(transform->index);
  const auto good = ivf->rabitq;
  for (auto metric : {faiss::METRIC_INNER_PRODUCT, faiss::METRIC_Lp}) {
    ivf->rabitq.metric_type = metric;
    EXPECT_THROW(SearcherOn(meta, built), Error);
    // As written to a file, and read by list, too.
    faiss::write_index(transform, corrupt_path.str().c_str());
    auto by_list = meta;
    by_list.index_reader_options()["cache_index_block"] = true;
    EXPECT_ANY_THROW(SearcherOn(by_list, ReadWith(by_list, corrupt_path.str(), nullptr)));
    ivf->rabitq = good;
  }
  ivf->rabitq.code_size += 8;
  EXPECT_THROW(SearcherOn(meta, built), Error);
  ivf->rabitq = good;
  // A chain whose dimensions do not follow from one another would write past the end of a query.
  auto* rotation = transform->chain.back();
  rotation->d_out *= 2;
  EXPECT_THROW(SearcherOn(meta, built), Error);
  rotation->d_out /= 2;
  transform->d /= 2;
  EXPECT_THROW(SearcherOn(meta, built), Error);
  transform->d *= 2;
  // Written without its lists.
  auto* lists = ivf->invlists;
  ivf->invlists = nullptr;
  EXPECT_THROW(SearcherOn(meta, built), Error);
  ivf->invlists = lists;
  EXPECT_NO_THROW(SearcherOn(meta, built));
}

// The header of the lists, as the list-by-list reader reads it: "ilar", the number of lists, the
// code size, "full" and the vector of the list sizes.
TEST(IvfRaBitQTest, ACorruptListHeaderIsRefused) {
  auto meta = IvfMeta(kVariants[0]);
  meta.index_reader_options()["cache_index_block"] = true;
  const auto d = MakeDataset(false);
  TempPath path("ivf_list_header"), corrupt_path("ivf_list_header_corrupt");
  Build(meta, d, true, path.str());
  std::ifstream in(path.str(), std::ios::binary);
  const std::string good((std::istreambuf_iterator<char>(in)), {});
  const size_t header = good.find("ilar");
  ASSERT_NE(header, std::string::npos);
  ASSERT_EQ(good.compare(header + 20, 4, "full"), 0);
  auto expect_refused = [&](const std::string& bytes) {
    std::ofstream(corrupt_path.str(), std::ios::binary) << bytes;
    EXPECT_ANY_THROW(ReadWith(meta, corrupt_path.str(), nullptr));
    EXPECT_ANY_THROW(ReadWith(meta, corrupt_path.str(),
                              std::make_shared<MemoryFileReader>(corrupt_path.str(), false)));
  };
  // With its row id, a code of this size takes 2^64 bytes, which is 0.
  std::string bytes = good;
  const uint64_t code_size = -sizeof(int64_t);
  bytes.replace(header + 12, 8, reinterpret_cast<const char*>(&code_size), 8);
  expect_refused(bytes);
  // Pairs of a list and its size, but only half of one.
  bytes = good;
  const uint64_t half_a_pair[] = {1, 0};
  bytes.replace(header + 20, 4, "sprs");
  bytes.replace(header + 24, 16, reinterpret_cast<const char*>(half_a_pair), 16);
  expect_refused(bytes);
}

// Wherever Flush() runs out of memory, on a thread that adds rows to their lists too, it ends in an
// exception.
TEST(IvfRaBitQTest, NoMemoryEndsInAnException) {
  ExpectNoMemoryThrows(IvfMeta(kVariants[2]));
  auto meta = IvfMeta(kVariants[1]);
  meta.index_writer_options()["emeans_epochs"] = 3;
  ExpectNoMemoryThrows(meta);
  meta = IvfMeta(kVariants[2]);
  meta.index_params()["rabitq_nbits"] = 4;
  ExpectNoMemoryThrows(meta);
}

TEST(IvfRaBitQTest, FewerRowsThanListsFailTheFlush) {
  const auto meta = IvfMeta(kVariants[0]);
  const auto d = MakeDataset(false, 10);
  TempPath path("ivf_too_few");
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->Open(path.str()).Add({View(d.base.data(), 10)});
  EXPECT_THROW(builder->Flush(), Error);
}

TEST(IvfRaBitQTest, BitsOutsideOneToEightAreRefused) {
  auto meta = IvfMeta(kVariants[0]);
  for (int bits : {-1, 0, 9, 256}) {
    meta.index_params()["rabitq_nbits"] = bits;
    EXPECT_THROW(IndexFactory::CreateBuilderFromMeta(meta), Error) << bits;
  }
}

TEST(IvfRaBitQTest, TheMemoryEstimateCoversCodesCentroidsAndRotation) {
  auto meta = IvfMeta(kVariants[0]);
  const auto d = MakeDataset(false);
  TempPath path("ivf_memory");
  Build(meta, d, true, path.str());
  auto whole = ReadWith(meta, path.str(), nullptr);
  const size_t lists = static_cast<size_t>(kRows) * (kCodeSize + sizeof(int64_t));
  const size_t centroids = static_cast<size_t>(kNlist) * kPadded * sizeof(float);
  const size_t signs = 3 * kPadded * sizeof(float);
  EXPECT_GE(whole->EstimateMemoryUsage(), lists + centroids + signs);

  // Read by list, the lists are charged by their own cache entries.
  meta.index_reader_options()["cache_index_block"] = true;
  auto by_list = ReadWith(meta, path.str(), nullptr);
  EXPECT_GE(by_list->EstimateMemoryUsage(), centroids + signs);
  EXPECT_LT(by_list->EstimateMemoryUsage(), whole->EstimateMemoryUsage() - lists / 2);
}

TEST(IvfRaBitQTest, FiltersAndRangeSearchWork) {
  const auto meta = IvfMeta(kVariants[2]);  // cosine
  const auto d = MakeDataset(false);
  TempPath path("ivf_filter_range");
  auto searcher = SearcherOn(meta, Build(meta, d, true, path.str()));

  const int64_t limit = kIdBase + kIdStep * (kRows / 2);
  RangeIdFilter filter(kIdBase, limit);
  auto filtered = SearchAll(searcher.get(), d, kK * kKFactor, &filter);
  for (int64_t id : filtered.ids) {
    if (id >= 0) EXPECT_LT(id, limit);
  }

  std::vector<int64_t> ids(kK);
  std::vector<float> sim(kK);
  searcher->AnnSearch(Query(d, 0), kK, ids.data(), reinterpret_cast<uint8_t*>(sim.data()));
  std::vector<int64_t> range_ids;
  std::vector<float> range_sim;
  searcher->RangeSearch(Query(d, 0), sim[kK - 1], kK, AnnSearcher::kDescending, &range_ids,
                        &range_sim);
  EXPECT_FALSE(range_ids.empty());
  EXPECT_LE(range_ids.size(), static_cast<size_t>(kK));
  EXPECT_TRUE(std::is_sorted(range_sim.rbegin(), range_sim.rend()));
  for (float s : range_sim) {
    EXPECT_GE(s, sim[kK - 1] - 1e-5f);
    EXPECT_LE(s, 1.0f);
  }
}

}  // namespace tenann
