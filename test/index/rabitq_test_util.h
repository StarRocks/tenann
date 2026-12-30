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

// Shared by the RaBitQ tests: a clustered dataset whose dimension the rotation has to pad, exact
// re-ranking as CD does it, and references built with faiss alone.

#pragma once

#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexHNSW.h"
#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexRaBitQ.h"
#include "faiss/VectorTransform.h"
#include "gtest/gtest.h"
#include "tenann/builder/faiss_hnsw_index_builder.h"
#include "tenann/common/error.h"
#include "tenann/common/seq_view.h"
#include "tenann/factory/ann_searcher_factory.h"
#include "tenann/factory/index_factory.h"
#include "tenann/index/index_cache.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/rabitq_util.h"
#include "tenann/searcher/id_filter.h"
#include "tenann/store/index_file_reader.h"
#include "tenann/store/index_meta.h"
#include "test/alloc_failure_injector.h"

namespace tenann {
namespace rabitq_test {

constexpr int kDim = 600;  // the rotation pads it to a multiple of 256, two blocks: 512 + 256
constexpr int kPadded = 768;
constexpr int kPaddedForMoreBits = 640;                        // a multiple of 64: 512 + 128
constexpr size_t kCodeSize = kPadded / 8 + 2 * sizeof(float);  // sign bits + two factors

// With more bits, the other bits, their two factors and the error bound of the sign bits as well.
constexpr size_t CodeSize(int bits) {
  return bits == 1 ? kCodeSize : kPaddedForMoreBits * bits / 8 + 5 * sizeof(float);
}
constexpr int kRows = 4000;
constexpr int kQueries = 100;
constexpr int kK = 10;
constexpr int kKFactor = 3;  // candidates per result, as CD asks for
constexpr int kNlist = 32;
constexpr int64_t kIdBase = 1000;
constexpr int64_t kIdStep = 3;

struct Variant {
  const char* name;
  MetricType metric;
  bool normed;  // rows (and queries) come normalized: no L2Norm in the chain
  const char* cosine_backend;
};

const Variant kVariants[] = {
    {"l2", MetricType::kL2Distance, false, "l2"},
    {"ip", MetricType::kInnerProduct, false, "l2"},
    {"cos_l2", MetricType::kCosineSimilarity, false, "l2"},
    {"cos_ip", MetricType::kCosineSimilarity, false, "inner_product"},
    {"cos_normed", MetricType::kCosineSimilarity, true, "l2"},
};

struct Dataset {
  std::vector<float> base;
  std::vector<float> queries;
  std::vector<int64_t> ids;
};

inline void Normalize(std::vector<float>* rows) {
  for (size_t i = 0; i < rows->size() / kDim; i++) {
    float* row = rows->data() + i * kDim;
    double norm = 0;
    for (int j = 0; j < kDim; j++) norm += row[j] * row[j];
    norm = std::sqrt(norm);
    for (int j = 0; j < kDim; j++) row[j] = static_cast<float>(row[j] / norm);
  }
}

// Rows scattered around 40 centres: a row's neighbours are clearly closer than the rest, as in
// embeddings, which 1-bit codes then have to tell apart from the next cluster.
inline Dataset MakeDataset(bool normalize, int rows = kRows, uint32_t seed = 7) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_int_distribution<int> pick(0, 39);
  std::vector<float> centres(40 * kDim);
  for (auto& v : centres) v = 3.0f * normal(rng);
  auto sample = [&](int n, std::vector<float>* out) {
    out->resize(static_cast<size_t>(n) * kDim);
    for (int i = 0; i < n; i++) {
      const int c = pick(rng);
      for (int j = 0; j < kDim; j++) (*out)[i * kDim + j] = centres[c * kDim + j] + normal(rng);
    }
  };
  Dataset d;
  sample(rows, &d.base);
  sample(kQueries, &d.queries);
  if (normalize) {
    Normalize(&d.base);
    Normalize(&d.queries);
  }
  d.ids.resize(rows);
  for (int i = 0; i < rows; i++) d.ids[i] = kIdBase + kIdStep * i;
  return d;
}

// The same data in another unit: distances keep their order.
inline Dataset Scaled(Dataset d, float scale) {
  for (auto& v : d.base) v *= scale;
  for (auto& v : d.queries) v *= scale;
  return d;
}

// The same data away from the origin, where the mean of embeddings usually lies.
inline Dataset Shifted(Dataset d, float offset) {
  for (auto& v : d.base) v += offset;
  for (auto& v : d.queries) v += offset;
  return d;
}

// Higher is better, whatever the metric.
inline double Score(MetricType metric, const float* a, const float* b) {
  double dot = 0, aa = 0, bb = 0, l2 = 0;
  for (int j = 0; j < kDim; j++) {
    dot += a[j] * b[j];
    aa += a[j] * a[j];
    bb += b[j] * b[j];
    l2 += (a[j] - b[j]) * (a[j] - b[j]);
  }
  switch (metric) {
    case MetricType::kL2Distance:
      return -l2;
    case MetricType::kInnerProduct:
      return dot;
    default:
      return dot / std::sqrt(aa * bb);
  }
}

class TempPath {
 public:
  explicit TempPath(const std::string& tag) {
    std::string tmpl = "/tmp/tenann_rabitq_" + tag + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int fd = mkstemp(buf.data());
    EXPECT_NE(fd, -1);
    close(fd);
    path_ = buf.data();
  }
  ~TempPath() { std::remove(path_.c_str()); }
  const std::string& str() const { return path_; }

 private:
  std::string path_;
};

inline IndexMeta HnswMeta(const Variant& v) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.SetIndexType(IndexType::kFaissHnsw);
  meta.common_params()["dim"] = kDim;
  meta.common_params()["metric_type"] = v.metric;
  meta.common_params()["is_vector_normed"] = v.normed;
  meta.index_params()["M"] = 16;
  meta.index_params()["efConstruction"] = 40;
  meta.index_params()["quantizer"] = static_cast<int>(ScalarQuantizerType::kRaBitQ);
  meta.search_params()["efSearch"] = 64;
  meta.index_writer_options()["cosine_backend"] = v.cosine_backend;
  return meta;
}

inline ArraySeqView View(const float* rows, int n) {
  return ArraySeqView{.data = reinterpret_cast<const uint8_t*>(rows),
                      .dim = static_cast<uint32_t>(kDim),
                      .size = static_cast<uint32_t>(n),
                      .elem_type = PrimitiveType::kFloatType};
}

inline PrimitiveSeqView Query(const Dataset& d, int i) {
  return PrimitiveSeqView{.data = reinterpret_cast<const uint8_t*>(d.queries.data() + i * kDim),
                          .size = static_cast<uint32_t>(kDim),
                          .elem_type = PrimitiveType::kFloatType};
}

// Adds the rows in batches, as CD does, writes the index to `path` and returns it.
inline IndexRef Build(const IndexMeta& meta, const Dataset& d, bool custom_ids,
                      const std::string& path, int rows = -1) {
  if (rows < 0) rows = d.base.size() / kDim;
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  if (custom_ids) builder->EnableCustomRowId();
  builder->Open(path);
  constexpr int kBatch = 1000;
  for (int first = 0; first < rows; first += kBatch) {
    const int n = std::min(kBatch, rows - first);
    builder->Add({View(d.base.data() + first * kDim, n)},
                 custom_ids ? d.ids.data() + first : nullptr);
  }
  builder->Flush();
  auto ref = builder->index_ref();
  builder->Close();
  return ref;
}

// Fails one allocation of a Flush(), all over it on 4 threads and at each of its last 40 on one,
// where every Flush() makes the same allocations: it throws and the process goes on.
inline void ExpectNoMemoryThrows(const IndexMeta& meta) {
  const int threads = omp_get_max_threads();
  omp_set_num_threads(4);
  const auto d = MakeDataset(false);
  TempPath path("no_memory");
  // Returns the allocations of a Flush() whose k-th one fails; none does for 0.
  auto flush = [&](long k) {
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->EnableCustomRowId().Open(path.str());
    builder->Add({View(d.base.data(), kRows)}, d.ids.data());
    AllocFailureInjector::Arm(k);
    try {
      builder->Flush();
    } catch (...) {
      AllocFailureInjector::Disarm();
      throw;
    }
    const long count = AllocFailureInjector::Disarm();
    builder->Close();
    return count;
  };
  const long total = flush(0);
  int thrown = 0, failed = 0;
  auto fail_at = [&](long k) {
    try {
      flush(k);
    } catch (const Error&) {
      thrown++;
    } catch (const std::exception&) {
      thrown++;
    }
    failed += AllocFailureInjector::fired();
  };
  for (int i = 1; i <= 40; i++) fail_at(total * i / 41);
  omp_set_num_threads(1);
  const long serial_total = flush(0);
  for (int i = 0; i < 40; i++) fail_at(serial_total - i);
  omp_set_num_threads(4);
  EXPECT_GT(failed, 70);
  EXPECT_GT(thrown, failed * 3 / 4);
  EXPECT_NO_THROW(flush(0));
  omp_set_num_threads(threads);
}

struct Results {
  std::vector<int64_t> ids;
  std::vector<float> scores;
  bool operator==(const Results& o) const { return ids == o.ids && scores == o.scores; }
};

inline Results SearchAll(AnnSearcher* searcher, const Dataset& d, int k,
                         const IdFilter* filter = nullptr) {
  Results r;
  r.ids.resize(static_cast<size_t>(kQueries) * k);
  r.scores.resize(r.ids.size());
  for (int i = 0; i < kQueries; i++) {
    searcher->AnnSearch(Query(d, i), k, r.ids.data() + i * k,
                        reinterpret_cast<uint8_t*>(r.scores.data() + i * k), filter);
  }
  return r;
}

inline int64_t RowOf(int64_t id, bool custom_ids) {
  return custom_ids ? (id - kIdBase) / kIdStep : id;
}

// recall@kK of the candidates once re-ranked on the original vectors, as CD does. With kK
// candidates a query it is the recall of the index alone.
inline double RerankRecall(const Results& r, const Dataset& d, MetricType metric, bool custom_ids) {
  const int rows = d.base.size() / kDim;
  const int candidates = r.ids.size() / kQueries;
  double hits = 0;
  for (int q = 0; q < kQueries; q++) {
    const float* query = d.queries.data() + q * kDim;
    std::vector<std::pair<double, int64_t>> exact(rows);
    for (int i = 0; i < rows; i++) {
      const double score = Score(metric, query, d.base.data() + i * kDim);
      exact[i] = {std::isfinite(score) ? score : -INFINITY, i};
    }
    std::partial_sort(exact.begin(), exact.begin() + kK, exact.end(), std::greater<>());
    std::vector<std::pair<double, int64_t>> reranked;
    for (int c = 0; c < candidates; c++) {
      const int64_t id = r.ids[q * candidates + c];
      if (id < 0) continue;
      const int64_t row = RowOf(id, custom_ids);
      reranked.push_back({Score(metric, query, d.base.data() + row * kDim), row});
    }
    std::sort(reranked.begin(), reranked.end(), std::greater<>());
    for (int a = 0; a < kK && a < static_cast<int>(reranked.size()); a++) {
      for (int b = 0; b < kK; b++) {
        if (reranked[a].second == exact[b].second) {
          hits += 1;
          break;
        }
      }
    }
  }
  return hits / (kQueries * kK);
}

inline std::shared_ptr<AnnSearcher> SearcherOn(const IndexMeta& meta, IndexRef ref) {
  auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
  searcher->AttachIndexRef(std::move(ref));
  return searcher;
}

// The data with the mean of the rows taken off rows and queries, but for what float arithmetic can
// leave of it: 1e-7 of a row's length, where codes made with the difference of two squared lengths
// lose most.
inline Dataset Centred(Dataset d) {
  std::vector<double> mean(kDim);
  const int rows = d.base.size() / kDim;
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < kDim; j++) mean[j] += static_cast<double>(d.base[i * kDim + j]) / rows;
  }
  for (auto* x : {&d.base, &d.queries}) {
    for (size_t i = 0; i < x->size(); i++) (*x)[i] -= static_cast<float>(mean[i % kDim]) - 3e-7f;
  }
  return d;
}

// Filters and ranges over codes of 8 bits per dimension: a row that the estimate by one bit wrongly
// put out of the range, or among the filtered rows, would be missing here.
inline void ExpectFiltersAndRangesHold(const IndexMeta& meta, const Variant& v) {
  const auto d = MakeDataset(false);
  TempPath path("filters_ranges");
  auto searcher = SearcherOn(meta, Build(meta, d, true, path.str()));
  const int64_t limit = kIdBase + kIdStep * (kRows / 4);
  RangeIdFilter filter(kIdBase, limit);
  const bool l2 = v.metric == MetricType::kL2Distance;
  double found = 0, wanted = 0;
  for (int q = 0; q < kQueries; q++) {
    std::vector<std::pair<double, int64_t>> exact(kRows / 4);
    for (int i = 0; i < kRows / 4; i++) {
      exact[i] = {Score(v.metric, d.queries.data() + q * kDim, d.base.data() + i * kDim), d.ids[i]};
    }
    std::sort(exact.begin(), exact.end(), std::greater<>());
    // Between the 20th and the 21st row, so that the estimates' small errors seldom matter.
    const double middle = (exact[19].first + exact[20].first) / 2;
    for (int64_t max_results : {-1, 100}) {
      std::vector<int64_t> ids;
      std::vector<float> scores;
      searcher->RangeSearch(Query(d, q), static_cast<float>(l2 ? -middle : middle), max_results,
                            l2 ? AnnSearcher::kAscending : AnnSearcher::kDescending, &ids, &scores,
                            &filter);
      for (int64_t id : ids) EXPECT_LT(id, limit);
      EXPECT_LE(ids.size(), 22u);
      for (int i = 0; i < 20; i++) found += std::count(ids.begin(), ids.end(), exact[i].second);
      wanted += 20;
    }
  }
  EXPECT_GE(found / wanted, 0.97);
}

// By inner product the length of a query changes neither the results nor their order, only the
// scores, in proportion. Powers of two, so that all of it holds exactly. `min_recall`: what the
// data allows, and a query searched at a poor length does not reach.
inline void ExpectSameResultsAtAnyQueryLength(const IndexMeta& meta, const Dataset& d,
                                              double min_recall) {
  TempPath path("query_length");
  auto searcher = SearcherOn(meta, Build(meta, d, true, path.str()));
  const auto expected = SearchAll(searcher.get(), d, kK * kKFactor);
  EXPECT_GE(RerankRecall(expected, d, MetricType::kInnerProduct, true), min_recall);
  // The scores are those of the rows, not only in their order.
  double off = 0;
  for (int i = 0; i < kQueries; i++) {
    const int64_t row = RowOf(expected.ids[i * kK * kKFactor], true);
    const double exact =
        Score(MetricType::kInnerProduct, &d.queries[i * kDim], &d.base[row * kDim]);
    off += std::abs(expected.scores[i * kK * kKFactor] / exact - 1) / kQueries;
  }
  EXPECT_LT(off, 0.05);
  std::vector<int64_t> range_ids;
  std::vector<float> range_scores;
  const float bound = expected.scores[kK];
  searcher->RangeSearch(Query(d, 0), bound, -1, AnnSearcher::kDescending, &range_ids,
                        &range_scores);
  EXPECT_FALSE(range_ids.empty());
  for (float factor : {0x1p-40f, 1.0f / 64, 64.0f, 0x1p40f}) {
    auto scaled = d;
    for (float& v : scaled.queries) v *= factor;
    const auto results = SearchAll(searcher.get(), scaled, kK * kKFactor);
    EXPECT_EQ(results.ids, expected.ids) << factor;
    for (size_t i = 0; i < results.scores.size(); i++) {
      if (results.ids[i] >= 0) ASSERT_EQ(results.scores[i], expected.scores[i] * factor) << factor;
    }
    std::vector<int64_t> ids;
    std::vector<float> scores;
    searcher->RangeSearch(Query(scaled, 0), bound * factor, -1, AnnSearcher::kDescending, &ids,
                          &scores);
    EXPECT_EQ(ids, range_ids) << factor;
  }
  // A query of length zero is searched as it is.
  auto zero = d;
  std::fill(zero.queries.begin(), zero.queries.end(), 0.0f);
  EXPECT_NO_THROW(SearchAll(searcher.get(), zero, kK));
}

// Rows that are not finite, or too long for their squared length, are not found, and do not keep
// the others from being found, up to `loss`.
inline void ExpectOnlyFiniteRowsAreFound(const IndexMeta& meta, const Variant& v, double loss) {
  const auto clean = MakeDataset(v.normed);
  auto d = clean;
  std::vector<int64_t> bad;
  for (int i = 0; i < kRows; i += 20) {
    float* row = d.base.data() + i * kDim;
    int kind = i / 20 % 3;
    // By inner product an infinite row is every other row's best neighbour, in any HNSW graph.
    if (kind == 1 && v.metric == MetricType::kInnerProduct) kind = 0;
    if (kind == 0) row[i % kDim] = NAN;
    if (kind == 1) row[i % kDim] = INFINITY;
    if (kind == 2) {
      if (v.metric != MetricType::kL2Distance) continue;  // it has a direction
      for (int j = 0; j < kDim; j++) row[j] *= 1e25f;
    }
    bad.push_back(d.ids[i]);
  }
  TempPath path("not_finite"), clean_path("finite");
  const auto results =
      SearchAll(SearcherOn(meta, Build(meta, d, true, path.str())).get(), d, kK * kKFactor);
  int found = 0;
  for (int64_t id : results.ids) found += std::binary_search(bad.begin(), bad.end(), id);
  EXPECT_EQ(found, 0);
  const auto clean_results = SearchAll(
      SearcherOn(meta, Build(meta, clean, true, clean_path.str())).get(), clean, kK * kKFactor);
  EXPECT_GE(RerankRecall(results, d, v.metric, true),
            RerankRecall(clean_results, clean, v.metric, true) - loss);
}

// One row a million times longer than the others leaves them as easy to find, up to `loss`.
inline void ExpectOneVeryLongRowDoesNoHarm(const IndexMeta& meta, MetricType metric, double loss) {
  const auto clean = MakeDataset(false);
  auto d = clean;
  for (int j = 0; j < kDim; j++) d.base[j] *= 1e6f;
  TempPath path("long_row"), clean_path("long_row_clean");
  const auto results =
      SearchAll(SearcherOn(meta, Build(meta, d, true, path.str())).get(), d, kK * kKFactor);
  const auto clean_results = SearchAll(
      SearcherOn(meta, Build(meta, clean, true, clean_path.str())).get(), clean, kK * kKFactor);
  EXPECT_GE(RerankRecall(results, d, metric, true),
            RerankRecall(clean_results, clean, metric, true) - loss);
}

// One searcher answers many threads as it answers one.
inline void ExpectConcurrentSearchesAgree(const IndexMeta& meta) {
  const auto d = MakeDataset(false);
  TempPath path("concurrent");
  auto searcher = SearcherOn(meta, Build(meta, d, true, path.str()));
  const auto expected = SearchAll(searcher.get(), d, kK * kKFactor);
  std::vector<Results> results(8);
  std::vector<std::thread> threads;
  for (auto& r : results) {
    threads.emplace_back([&] { r = SearchAll(searcher.get(), d, kK * kKFactor); });
  }
  for (auto& t : threads) t.join();
  for (const auto& r : results) EXPECT_EQ(r, expected);
}

// Reads the index file as a remote reader would, and optionally supplies the memory faiss
// deserializes large arrays into, recording what it was asked for.
class MemoryFileReader : public IndexFileReader {
 public:
  class Owner : public MemoryOwner {
   public:
    explicit Owner(size_t bytes) : block(new uint8_t[bytes]) {}
    std::unique_ptr<uint8_t[]> block;
  };

  MemoryFileReader(const std::string& path, bool supply) : filename_(path), supply_(supply) {
    FILE* fp = fopen(path.c_str(), "rb");
    EXPECT_NE(fp, nullptr);
    fseek(fp, 0, SEEK_END);
    bytes_.resize(ftell(fp));
    fseek(fp, 0, SEEK_SET);
    EXPECT_EQ(fread(bytes_.data(), 1, bytes_.size(), fp), bytes_.size());
    fclose(fp);
  }

  // faiss reads an empty array as (nullptr, 0), which memcpy must not be given.
  int64_t Read(void* data, int64_t count) override {
    count = std::min<int64_t>(count, bytes_.size() - position_);
    if (count <= 0) return 0;
    std::memcpy(data, bytes_.data() + position_, count);
    position_ += count;
    return count;
  }
  int64_t ReadAt(int64_t offset, void* data, int64_t count) override {
    count = std::min<int64_t>(count, bytes_.size() - offset);
    if (count <= 0) return 0;
    std::memcpy(data, bytes_.data() + offset, count);
    return count;
  }
  void Seek(int64_t position) override { position_ = position; }
  int64_t GetSize() override { return bytes_.size(); }
  const std::string& filename() const override { return filename_; }

  void* AllocateForRead(size_t bytes, std::shared_ptr<MemoryOwner>* owner) override {
    requested.push_back(bytes);
    if (!supply_) return nullptr;
    auto o = std::make_shared<Owner>(bytes);
    void* p = o->block.get();
    *owner = std::move(o);
    return p;
  }

  std::vector<size_t> requested;

 private:
  std::string filename_;
  bool supply_;
  std::vector<uint8_t> bytes_;
  int64_t position_ = 0;
};

inline IndexRef ReadWith(const IndexMeta& meta, const std::string& path,
                         std::shared_ptr<IndexFileReader> file_reader) {
  auto reader = IndexFactory::CreateReaderFromMeta(meta);
  reader->SetIndexCache(GetGlobalIndexCache());
  if (file_reader) reader->SetFileReader(file_reader);
  return reader->ReadIndexFile(path);
}

// The rows as the index encodes them: normalized for cosine, then rotated.
inline std::vector<float> RotatedRows(const std::vector<float>& rows, const Variant& v) {
  std::vector<float> x = rows;
  if (v.metric == MetricType::kCosineSimilarity && !v.normed) Normalize(&x);
  const size_t n = x.size() / kDim;
  std::vector<float> out(n * kPadded);
  rabitq::MakeRotation(kDim, 1)->apply_noalloc(n, x.data(), out.data());
  return out;
}

inline faiss::MetricType PhysicalMetric(const Variant& v) {
  const bool ip =
      v.metric == MetricType::kInnerProduct || (v.metric == MetricType::kCosineSimilarity &&
                                                std::string(v.cosine_backend) == "inner_product");
  return ip ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2;
}

// What 1-bit codes allow on this data: every code scanned (no graph, no lists skipped), built with
// faiss alone. `ivf`: codes of the residuals to faiss-trained lists, else to the rows' mean.
inline double ReferenceRecall(const Dataset& d, const Variant& v, bool ivf) {
  const auto rows = RotatedRows(d.base, v);
  const auto queries = RotatedRows(d.queries, v);
  const size_t n = rows.size() / kPadded;
  const faiss::MetricType metric = PhysicalMetric(v);
  Results r;
  r.ids.resize(static_cast<size_t>(kQueries) * kK * kKFactor);
  r.scores.resize(r.ids.size());
  if (ivf) {
    faiss::IndexFlat quantizer(kPadded, metric);
    faiss::IndexIVFRaBitQ index(&quantizer, kPadded, kNlist, metric, true, 1);
    index.qb = kRaBitQQueryBits;
    index.cp.spherical = metric == faiss::METRIC_INNER_PRODUCT;
    index.train(n, rows.data());
    index.add(n, rows.data());
    index.nprobe = kNlist;
    index.search(kQueries, queries.data(), kK * kKFactor, r.scores.data(), r.ids.data());
  } else {
    faiss::IndexRaBitQ index(kPadded, metric, 1);
    index.qb = kRaBitQQueryBits;
    index.train(n, rows.data());
    index.add(n, rows.data());
    index.search(kQueries, queries.data(), kK * kKFactor, r.scores.data(), r.ids.data());
  }
  return RerankRecall(r, d, v.metric, /*custom_ids=*/false);
}

}  // namespace rabitq_test
}  // namespace tenann
