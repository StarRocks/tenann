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

// HNSW built through HnswBuildStorage: rows staged in place, graph built per flush batch below
// the IDMap / L2Norm wrappers, optional 8-bit build distances, SQ/PQ storage encoded at Flush.

#include <omp.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexPQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/impl/FaissAssert.h"
#include "faiss/impl/IDSelector.h"
#include "faiss/impl/io.h"
#include "faiss/index_factory.h"
#include "faiss/index_io.h"
#include "faiss/utils/distances.h"
#include "gtest/gtest.h"
#include "tenann/common/logging.h"
#include "tenann/common/seq_view.h"
#include "tenann/factory/ann_searcher_factory.h"
#include "tenann/factory/index_factory.h"
#include "tenann/index/internal/faiss_index_util.h"
#include "tenann/index/internal/hnsw_build_storage.h"
#include "tenann/store/index_meta.h"
#include "tenann/store/index_type.h"
#include "test/faiss_test_base.h"

namespace tenann {

namespace {

IndexMeta MakeMeta(uint32_t dim, MetricType metric, bool int8_build) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.SetIndexType(IndexType::kFaissHnsw);
  meta.common_params()["dim"] = static_cast<int>(dim);
  meta.common_params()["is_vector_normed"] = false;
  meta.common_params()["metric_type"] = metric;
  meta.index_params()["M"] = 16;
  meta.index_params()["efConstruction"] = 40;
  meta.search_params()["efSearch"] = 64;
  meta.index_writer_options()["write_index_cache"] = false;
  meta.index_writer_options()["hnsw_int8_build"] = int8_build;
  meta.index_reader_options()["cache_index_file"] = false;
  return meta;
}

// Gaussian clusters: a graph over them is a real search problem, unlike the uniform noise of
// FaissTestBase::RandomVectors.
std::vector<float> ClusteredVectors(uint32_t n, uint32_t dim, int seed, float scale = 1.0f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  const uint32_t clusters = 20;
  std::vector<float> centers(clusters * dim);
  for (auto& c : centers) c = g(rng) * scale;
  std::vector<float> v(static_cast<size_t>(n) * dim);
  for (uint32_t i = 0; i < n; i++) {
    const float* c = centers.data() + (i % clusters) * dim;
    for (uint32_t j = 0; j < dim; j++)
      v[static_cast<size_t>(i) * dim + j] = c[j] + 0.3f * scale * g(rng);
  }
  return v;
}

std::string TempPath(const std::string& tag) {
  std::string t = "/tmp/tenann_hnsw_build_storage_" + tag + "_XXXXXX";
  std::vector<char> buf(t.begin(), t.end());
  buf.push_back('\0');
  int fd = mkstemp(buf.data());
  EXPECT_NE(fd, -1);
  close(fd);
  return buf.data();
}

ArraySeqView View(const std::vector<float>& data, size_t from, size_t rows, uint32_t dim) {
  return ArraySeqView{
      .data = reinterpret_cast<uint8_t*>(const_cast<float*>(data.data() + from * dim)),
      .dim = dim,
      .size = static_cast<uint32_t>(rows),
      .elem_type = PrimitiveType::kFloatType};
}

struct CountingAccountant : MemoryAccountant {
  void Charge(int64_t bytes) override {
    int64_t now = current += bytes;
    int64_t p = peak.load();
    while (now > p && !peak.compare_exchange_weak(p, now)) {
    }
  }
  void Release(int64_t bytes) override { current -= bytes; }
  std::atomic<int64_t> current{0};
  std::atomic<int64_t> peak{0};
};

// Feeds |data| the way StarRocks does: fixed-size batches with row ids and per-row null flags.
// Returns whether 8-bit distances served the build.
bool Build(const IndexMeta& meta, const std::vector<float>& data, uint32_t dim, size_t flush_rows,
           const std::string& path, const std::vector<uint8_t>* nulls = nullptr,
           MemoryAccountantPtr accountant = nullptr) {
  const size_t n = data.size() / dim;
  const size_t batch = 1000;
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->SetFlushThresholdRows(flush_rows);
  if (accountant) builder->SetMemoryAccountant(accountant);
  builder->EnableCustomRowId();
  builder->Open(path);
  std::vector<int64_t> ids(batch);
  std::vector<uint8_t> no_nulls(batch, 0);
  for (size_t off = 0; off < n; off += batch) {
    size_t m = std::min(batch, n - off);
    std::iota(ids.begin(), ids.begin() + m, static_cast<int64_t>(off));
    const uint8_t* nf = nulls ? nulls->data() + off : no_nulls.data();
    builder->Add({View(data, off, m, dim)}, ids.data(), nf);
  }
  builder->Flush();
  auto [id_map, transform, hnsw] =
      faiss_util::UnpackHnswMutable(static_cast<faiss::Index*>(builder->index_ref()->index_raw()));
  auto* storage = dynamic_cast<HnswBuildStorage*>(hnsw->storage);
  const bool int8_used = storage != nullptr && storage->int8_used();
  builder->Close();
  return int8_used;
}

// Exact top-k row ids over the (optionally normalized) rows that are not null, by L2 or by inner
// product.
std::vector<int64_t> ExactTopK(std::vector<float> base, const std::vector<float>& queries,
                               uint32_t dim, size_t k, bool normalize,
                               const std::vector<uint8_t>* nulls = nullptr,
                               bool inner_product = false) {
  const size_t n = base.size() / dim, nq = queries.size() / dim;
  std::vector<float> q = queries;
  if (normalize) {
    faiss::fvec_renorm_L2(dim, n, base.data());
    faiss::fvec_renorm_L2(dim, nq, q.data());
  }
  faiss::IndexFlat flat(dim, inner_product ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2);
  faiss::IndexIDMap idmap(&flat);
  std::vector<int64_t> ids;
  std::vector<float> rows;
  for (size_t i = 0; i < n; i++) {
    if (nulls && (*nulls)[i]) continue;
    ids.push_back(i);
    rows.insert(rows.end(), base.begin() + i * dim, base.begin() + (i + 1) * dim);
  }
  idmap.add_with_ids(ids.size(), rows.data(), ids.data());
  std::vector<float> dist(nq * k);
  std::vector<int64_t> out(nq * k);
  idmap.search(nq, q.data(), k, dist.data(), out.data());
  return out;
}

struct OmpThreads {
  explicit OmpThreads(int n) : saved(omp_get_max_threads()) { omp_set_num_threads(n); }
  ~OmpThreads() { omp_set_num_threads(saved); }
  int saved;
};

}  // namespace

class HnswBuildStorageTest : public FaissTestBase {
 protected:
  // Recall@k of the written index, searched through the searcher StarRocks uses, scored by
  // FaissTestBase::ComputeRecall.
  float Recall(const IndexMeta& meta, const std::string& path, const std::vector<float>& queries,
               uint32_t dim, size_t k, const std::vector<int64_t>& truth, int ef_search = 64) {
    auto searcher = AnnSearcherFactory::CreateSearcherFromMeta(meta);
    searcher->ReadIndex(path);
    searcher->SetSearchParamItem("efSearch", ef_search);
    nq() = queries.size() / dim;
    this->k() = k;
    accurate_query_result_ids() = truth;
    result_ids().assign(nq() * k, -1);
    for (size_t i = 0; i < nq(); i++) {
      auto qv = PrimitiveSeqView{
          .data = reinterpret_cast<uint8_t*>(const_cast<float*>(queries.data() + i * dim)),
          .size = dim,
          .elem_type = PrimitiveType::kFloatType};
      searcher->AnnSearch(qv, k, result_ids().data() + i * k);
    }
    return ComputeRecall();
  }
};

// With one thread, staging rows in place and building below the wrappers must give the graph
// faiss's own add_with_ids builds for the same batches: same neighbors, levels, row ids and
// (normalized) rows, whether the rows are on the heap or in a mapping charged to an accountant.
// 6000 rows also outgrow the storage's first 4096 rows while rows are staged.
TEST_F(HnswBuildStorageTest, SameIndexAsFaissAdd) {
  OmpThreads one(1);
  const uint32_t dim = 32;
  const size_t n = 6000, flush = 2500;
  auto data = ClusteredVectors(n, dim, 7);
  for (bool mapped : {false, true})
    for (MetricType metric : {MetricType::kCosineSimilarity, MetricType::kL2Distance}) {
      SCOPED_TRACE(std::to_string(static_cast<int>(metric)) + (mapped ? " mapped" : " heap"));
      auto meta = MakeMeta(dim, metric, /*int8_build=*/false);
      auto path = TempPath("same");
      Build(meta, data, dim, flush, path, nullptr,
            mapped ? std::make_shared<CountingAccountant>() : nullptr);
      std::unique_ptr<faiss::Index> got(faiss::read_index(path.c_str()));

      // Reference: the factory string tenann uses, rows added in the same batches.
      VectorIndexCommonParams cp;
      cp.dim = dim;
      cp.metric_type = static_cast<int>(metric);
      cp.is_vector_normed = false;
      FaissHnswIndexParams hp;
      hp.M = 16;
      auto repr = faiss_util::GetHnswRepr(cp, hp, /*use_custom_rowid=*/true);
      std::unique_ptr<faiss::Index> ref(faiss::index_factory(dim, repr.c_str(), faiss::METRIC_L2));
      auto [ref_ids, ref_tr, ref_hnsw] = faiss_util::UnpackHnswMutable(ref.get());
      ref_hnsw->hnsw.efConstruction = 40;
      std::vector<int64_t> ids(n);
      std::iota(ids.begin(), ids.end(), 0);
      for (size_t off = 0; off < n; off += flush) {
        size_t m = std::min(flush, n - off);
        ref->add_with_ids(m, data.data() + off * dim, ids.data() + off);
      }

      auto [got_ids, got_tr, got_hnsw] = faiss_util::UnpackHnswMutable(got.get());
      ASSERT_EQ(got->ntotal, static_cast<faiss::idx_t>(n));
      ASSERT_EQ((got_tr != nullptr), (ref_tr != nullptr));
      if (got_tr != nullptr) EXPECT_EQ(got_tr->ntotal, static_cast<faiss::idx_t>(n));
      EXPECT_EQ(got_ids->id_map, ref_ids->id_map);
      EXPECT_EQ(got_hnsw->hnsw.levels, ref_hnsw->hnsw.levels);
      EXPECT_EQ(got_hnsw->hnsw.offsets, ref_hnsw->hnsw.offsets);
      const auto& gn = got_hnsw->hnsw.neighbors;
      const auto& rn = ref_hnsw->hnsw.neighbors;
      ASSERT_EQ(gn.size(), rn.size());
      EXPECT_TRUE(std::equal(gn.data(), gn.data() + gn.size(), rn.data()));
      EXPECT_EQ(got_hnsw->hnsw.entry_point, ref_hnsw->hnsw.entry_point);
      auto* got_flat = dynamic_cast<faiss::IndexFlatL2*>(got_hnsw->storage);
      auto* ref_flat = dynamic_cast<faiss::IndexFlat*>(ref_hnsw->storage);
      ASSERT_NE(got_flat, nullptr) << "the build storage must be written as a plain IndexFlatL2";
      ASSERT_EQ(got_flat->codes.size(), ref_flat->codes.size());
      EXPECT_EQ(0, memcmp(got_flat->codes.data(), ref_flat->codes.data(), ref_flat->codes.size()));
      std::remove(path.c_str());
    }
}

// Every mapped byte is charged while held: the rows for the index's lifetime, the 8-bit codes until
// Flush(). The charge stays close to what is actually stored.
TEST_F(HnswBuildStorageTest, AccountantChargedForMappedRows) {
  const uint32_t dim = 32;
  const size_t n = 50000;
  auto data = ClusteredVectors(n, dim, 41);
  for (MetricType metric : {MetricType::kCosineSimilarity, MetricType::kInnerProduct}) {
    SCOPED_TRACE(static_cast<int>(metric));
    auto accountant = std::make_shared<CountingAccountant>();
    auto meta = MakeMeta(dim, metric, /*int8_build=*/true);
    auto path = TempPath("accountant");
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->SetFlushThresholdRows(20000);
    builder->SetMemoryAccountant(accountant);
    builder->EnableCustomRowId();
    builder->Open(path);
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<uint8_t> nulls(n, 0);
    builder->Add({View(data, 0, n, dim)}, ids.data(), nulls.data());
    const int64_t rows_bytes = static_cast<int64_t>(n) * dim * sizeof(float);
    const int64_t codes_bytes =
        !HnswBuildStorage::Int8BuildSupported()
            ? 0
            : static_cast<int64_t>(n) *
                  (dim + (metric == MetricType::kInnerProduct ? sizeof(float) : 0));
    builder->Flush();
    const int64_t page = sysconf(_SC_PAGESIZE);
    // The finished build keeps only the pages its rows need; the 8-bit codes are released.
    EXPECT_EQ(accountant->current.load(), (rows_bytes + page - 1) / page * page);
    EXPECT_GE(accountant->peak.load(), rows_bytes + codes_bytes);
    EXPECT_LE(accountant->peak.load(), (rows_bytes + codes_bytes) * 1.15 + (2 << 20));
    builder->Close();
    builder.reset();
    EXPECT_EQ(accountant->current.load(), 0);
    std::remove(path.c_str());
  }
}

TEST_F(HnswBuildStorageTest, NullRowsSkippedAndRowIdsKept) {
  const uint32_t dim = 32;
  const size_t n = 3000, k = 10;
  auto data = ClusteredVectors(n, dim, 21);
  std::vector<uint8_t> nulls(n, 0);
  for (size_t i = 0; i < n; i += 7) nulls[i] = 1;
  auto meta = MakeMeta(dim, MetricType::kL2Distance, true);
  auto path = TempPath("nulls");
  Build(meta, data, dim, 1000, path, &nulls);
  std::unique_ptr<faiss::Index> idx(faiss::read_index(path.c_str()));
  EXPECT_EQ(idx->ntotal, static_cast<faiss::idx_t>(n - (n + 6) / 7));
  // Querying with the rows themselves finds their own row ids and never a null row.
  std::vector<float> self(data.begin(), data.begin() + 200 * dim);
  auto truth = ExactTopK(data, self, dim, k, false, &nulls);
  EXPECT_GE(Recall(meta, path, self, dim, k, truth), 0.95f);
  std::remove(path.c_str());
}

// Rows on a low-dimensional manifold, like real embeddings: an 8-d latent point through a fixed
// random projection (|proj_seed|), plus a little noise. Isotropic high-dimensional noise has no
// near neighbors to find.
std::vector<float> ManifoldVectors(uint32_t n, uint32_t dim, int proj_seed, int seed) {
  const uint32_t latent = 8;
  std::mt19937 prng(proj_seed), rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  std::vector<float> w(latent * dim);
  for (auto& x : w) x = g(prng);
  std::vector<float> v(static_cast<size_t>(n) * dim);
  std::vector<float> z(latent);
  for (uint32_t i = 0; i < n; i++) {
    for (auto& x : z) x = g(rng);
    for (uint32_t j = 0; j < dim; j++) {
      float s = 0.05f * g(rng);
      for (uint32_t l = 0; l < latent; l++) s += z[l] * w[l * dim + j];
      v[static_cast<size_t>(i) * dim + j] = s;
    }
  }
  return v;
}

// 8-bit build distances only steer which edges are kept; the written index is float and searched as
// before.
TEST_F(HnswBuildStorageTest, Int8BuildRecallMatchesFloatBuild) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  struct Case {
    MetricType metric;
    uint32_t dim;  // 37: exercises the kernels' scalar tail
    const char* cosine_backend = "l2";
  };
  for (Case c : {Case{MetricType::kCosineSimilarity, 64}, Case{MetricType::kL2Distance, 37},
                 Case{MetricType::kInnerProduct, 37},
                 Case{MetricType::kCosineSimilarity, 64, "inner_product"}}) {
    SCOPED_TRACE(std::to_string(static_cast<int>(c.metric)) + " " + c.cosine_backend);
    const size_t n = 8000, k = 10;
    auto data = ManifoldVectors(n, c.dim, 5, 11);
    auto queries = ManifoldVectors(200, c.dim, 5, 12);
    const bool cosine = c.metric == MetricType::kCosineSimilarity;
    auto truth =
        ExactTopK(data, queries, c.dim, k, cosine, nullptr, c.metric == MetricType::kInnerProduct);
    float recall[2];
    for (int int8 = 0; int8 < 2; int8++) {
      auto meta = MakeMeta(c.dim, c.metric, int8 == 1);
      meta.index_writer_options()["cosine_backend"] = c.cosine_backend;
      auto path = TempPath("recall");
      EXPECT_EQ(Build(meta, data, c.dim, 3000, path), int8 == 1);
      // A small ef keeps recall below 1, where a worse graph shows.
      recall[int8] = Recall(meta, path, queries, c.dim, k, truth, /*ef_search=*/10);
      std::remove(path.c_str());
    }
    EXPECT_GE(recall[0], 0.8f) << "float build";
    EXPECT_GE(recall[1], recall[0] - 0.02f) << "float " << recall[0] << " int8 " << recall[1];
    printf("metric %d dim %u: recall@10 float build %.4f, int8 build %.4f\n",
           static_cast<int>(c.metric), c.dim, recall[0], recall[1]);
  }
}

// By inner product the build compares the rows as they are: lengths from 0.01 to 100 and a zero row
// take part in full, and only the directions are rounded.
TEST_F(HnswBuildStorageTest, Int8InnerProductsKeepTheLengths) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  for (uint32_t dim : {24u, 100u, 768u}) {
    SCOPED_TRACE(dim);
    const size_t n = 2000;
    auto data = ManifoldVectors(n, dim, 5, 21);
    std::mt19937 rng(22);
    std::uniform_real_distribution<float> exponent(-2, 2);
    for (size_t i = 0; i < n; i++) {
      const float length = i == 7 ? 0 : std::pow(10.0f, exponent(rng));
      const float norm = std::sqrt(faiss::fvec_norm_L2sqr(&data[i * dim], dim));
      for (uint32_t j = 0; j < dim; j++) data[i * dim + j] *= length / norm;
    }
    // Rows 1001 to 1999 point where rows 1 to 999 do, and are 10 times as long.
    for (size_t i = 1; i < 1000; i++) {
      for (uint32_t j = 0; j < dim; j++) data[(1000 + i) * dim + j] = 10 * data[i * dim + j];
    }
    HnswBuildStorage storage(dim, faiss::METRIC_INNER_PRODUCT, nullptr, /*int8_build=*/true);
    storage.add(n, data.data());
    std::unique_ptr<faiss::DistanceComputer> dis(storage.get_distance_computer());
    ASSERT_TRUE(storage.int8_used());

    const auto length = [&](const float* x) { return std::sqrt(faiss::fvec_norm_L2sqr(x, dim)); };
    // Once a row of the storage, once a query of its own.
    const std::vector<float> outside(&data[3 * dim], &data[4 * dim]);
    const float* stored = storage.get_xb() + 3 * dim;
    for (const float* q : {stored, outside.data()}) {
      dis->set_query(q);
      for (size_t i = 0; i < n; i += 4) {
        float four[4];
        dis->distances_batch_4(i, i + 1, i + 2, i + 3, four[0], four[1], four[2], four[3]);
        for (size_t t = 0; t < 4; t++) {
          const float* y = &data[(i + t) * dim];
          const float exact = faiss::fvec_inner_product(q, y, dim);
          ASSERT_NEAR(four[t], exact, 0.03f * length(q) * length(y)) << "row " << i + t;
          ASSERT_EQ((*dis)(i + t), four[t]) << "row " << i + t;
          ASSERT_EQ(dis->symmetric_dis(3, i + t), four[t]) << "row " << i + t;
          const float* z = &data[(n - 1 - i - t) * dim];  // neither row is the query
          ASSERT_NEAR(dis->symmetric_dis(i + t, n - 1 - i - t), faiss::fvec_inner_product(y, z, dim),
                      0.03f * length(y) * length(z))
              << "row " << i + t;
        }
      }
      EXPECT_EQ((*dis)(7), 0.0f) << "the zero row";
      for (size_t i = 1; i < 1000; i++) {
        if (i == 7) continue;
        const float near = (*dis)(i), far = (*dis)(1000 + i);
        ASSERT_NEAR(far, 10 * near, 0.02f * length(q) * length(&data[(1000 + i) * dim])) << i;
      }
    }
  }
}

// L2 rows have no known range: the 8-bit range comes from the first batch and must widen
// (re-encoding what is already in the graph) when a later batch falls outside it. Clipping the
// later rows instead collapses their codes, and the graph over them falls behind one built with
// float distances.
TEST_F(HnswBuildStorageTest, Int8RangeWidensForLaterBatches) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 32;
  const size_t n = 6000, k = 10;
  auto data = ManifoldVectors(n, dim, 5, 31);
  for (size_t i = (n / 2) * dim; i < n * dim; i++)
    data[i] *= 20.0f;  // rows the first batch never saw
  std::vector<float> queries = ManifoldVectors(200, dim, 5, 32);
  for (auto& x : queries) x *= 20.0f;
  auto truth = ExactTopK(data, queries, dim, k, false);
  float recall[2];
  for (int int8 = 0; int8 < 2; int8++) {
    auto meta = MakeMeta(dim, MetricType::kL2Distance, int8 == 1);
    auto path = TempPath("range");
    EXPECT_EQ(Build(meta, data, dim, 2000, path), int8 == 1);
    recall[int8] = Recall(meta, path, queries, dim, k, truth, /*ef_search=*/10);
    std::remove(path.c_str());
  }
  // One range over both scales coarsens the small rows a little (about 1.5 points here); clipping
  // costs ~10.
  EXPECT_GE(recall[1], recall[0] - 0.05f) << "float " << recall[0] << " int8 " << recall[1];
  printf("widened range: recall@10 float build %.4f, int8 build %.4f\n", recall[0], recall[1]);
}

// Rows of a later batch 20 times as long, by inner product: they do not cost the short rows of the
// first batch their codes, as the range is one of directions.
TEST_F(HnswBuildStorageTest, Int8InnerProductBuildTakesRowsOfAnyLength) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 32;
  const size_t n = 6000, k = 10;
  auto data = ManifoldVectors(n, dim, 5, 31);
  std::mt19937 rng(33);
  std::uniform_real_distribution<float> wide(0.5f, 1.5f);
  for (size_t i = 0; i < n; i++) {
    const float norm = std::sqrt(faiss::fvec_norm_L2sqr(&data[i * dim], dim));
    const float length = wide(rng) * (i < n / 2 ? 1 : 20);
    for (uint32_t j = 0; j < dim; j++) data[i * dim + j] *= length / norm;
  }
  auto queries = ManifoldVectors(200, dim, 5, 32);
  auto truth = ExactTopK(data, queries, dim, k, false, nullptr, /*inner_product=*/true);
  float recall[2];
  for (int int8 = 0; int8 < 2; int8++) {
    auto meta = MakeMeta(dim, MetricType::kInnerProduct, int8 == 1);
    auto path = TempPath("lengths");
    EXPECT_EQ(Build(meta, data, dim, 2000, path), int8 == 1);
    recall[int8] = Recall(meta, path, queries, dim, k, truth, /*ef_search=*/10);
    std::remove(path.c_str());
  }
  EXPECT_GE(recall[1], recall[0] - 0.03f) << "float " << recall[0] << " int8 " << recall[1];
  printf("uneven lengths: recall@10 float build %.4f, int8 build %.4f\n", recall[0], recall[1]);
}

// A later batch that points elsewhere widens the range of the directions: the rows already coded are
// coded again, by the lengths kept with them, and the products over both batches stay right.
TEST_F(HnswBuildStorageTest, Int8InnerProductRangeWidensForLaterBatches) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 32;
  const size_t n = 3000;
  std::mt19937 rng(35);
  std::normal_distribution<float> normal;
  std::uniform_real_distribution<float> exponent(-1, 1);
  std::vector<float> data(2 * n * dim);
  for (size_t i = 0; i < 2 * n; i++) {
    float* x = &data[i * dim];
    // The first rows point close to (1, 1, ...), the later ones anywhere.
    for (uint32_t j = 0; j < dim; j++) x[j] = i < n ? 1 + 0.2f * normal(rng) : normal(rng);
    const float length = std::pow(10.0f, exponent(rng));
    const float norm = std::sqrt(faiss::fvec_norm_L2sqr(x, dim));
    for (uint32_t j = 0; j < dim; j++) x[j] *= length / norm;
  }
  HnswBuildStorage storage(dim, faiss::METRIC_INNER_PRODUCT, nullptr, /*int8_build=*/true);
  const auto length = [&](size_t i) {
    return std::sqrt(faiss::fvec_norm_L2sqr(&data[i * dim], dim));
  };
  for (size_t batch = 0; batch < 2; batch++) {
    SCOPED_TRACE(batch);
    storage.add(n, &data[batch * n * dim]);
    std::unique_ptr<faiss::DistanceComputer> dis(storage.get_distance_computer());
    ASSERT_TRUE(storage.int8_used());
    const size_t rows = (batch + 1) * n;
    for (size_t q : {size_t{0}, rows - 1}) {
      dis->set_query(storage.get_xb() + q * dim);
      for (size_t i = 0; i < rows; i++) {
        const float exact = faiss::fvec_inner_product(&data[q * dim], &data[i * dim], dim);
        ASSERT_NEAR((*dis)(i), exact, 0.03f * length(q) * length(i)) << "rows " << q << ", " << i;
      }
    }
  }
}

// A few rows that are all but one coordinate must fit the range too: clipped, they would seem close
// to every row, and the graph would link to little else. Rows at random have no neighbors closer
// than that, so they show it most.
TEST_F(HnswBuildStorageTest, Int8BuildKeepsSpikyRowsApart) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 128;
  const size_t n = 9000, k = 10;
  std::mt19937 rng(36);
  std::normal_distribution<float> normal;
  std::vector<float> data(n * dim), queries(200 * dim);
  for (float& v : data) v = normal(rng);
  for (float& v : queries) v = normal(rng);
  for (size_t i = 500; i < n; i += 1000) {  // 3 of the 3000 rows of a batch
    float* x = &data[i * dim];
    const float norm = std::sqrt(faiss::fvec_norm_L2sqr(x, dim));
    for (uint32_t j = 0; j < dim; j++) x[j] *= 0.05f;
    x[i / 1000] = norm;
  }
  for (MetricType metric :
       {MetricType::kL2Distance, MetricType::kInnerProduct, MetricType::kCosineSimilarity}) {
    SCOPED_TRACE(static_cast<int>(metric));
    const bool cosine = metric == MetricType::kCosineSimilarity;
    auto truth = ExactTopK(data, queries, dim, k, cosine, nullptr,
                           /*inner_product=*/metric != MetricType::kL2Distance);
    float recall[2];
    size_t links[2] = {0, 0};  // to the spiky rows
    for (int int8 = 0; int8 < 2; int8++) {
      auto meta = MakeMeta(dim, metric, int8 == 1);
      meta.index_writer_options()["cosine_backend"] = "inner_product";
      auto path = TempPath("spiky");
      EXPECT_EQ(Build(meta, data, dim, 3000, path), int8 == 1);
      recall[int8] = Recall(meta, path, queries, dim, k, truth, /*ef_search=*/100);
      std::unique_ptr<faiss::Index> index(faiss::read_index(path.c_str()));
      auto [id_map, transform, hnsw] = faiss_util::UnpackHnswMutable(index.get());
      for (size_t i = 0; i < n; i++) {
        size_t begin, end;
        hnsw->hnsw.neighbor_range(i, 0, &begin, &end);
        for (size_t j = begin; j < end; j++) links[int8] += hnsw->hnsw.neighbors[j] % 1000 == 500;
      }
      std::remove(path.c_str());
    }
    // Recall moves by 0.03 from build to build here; with these rows clipped it falls below 0.2.
    EXPECT_GE(recall[1], recall[0] - 0.08f) << "float " << recall[0] << " int8 " << recall[1];
    EXPECT_LE(links[1], 2 * links[0] + 100) << "links to 9 rows, float build " << links[0];
    printf("spiky rows: recall@10 float build %.4f, int8 build %.4f, links to them %zu / %zu\n",
           recall[0], recall[1], links[0], links[1]);
  }
}

// A couple of corrupt rows far outside the rest stretch the 8-bit range until the other rows have a
// few codes each, and the build distances between those rows would collapse. It goes on with float
// distances.
TEST_F(HnswBuildStorageTest, Int8BuildGivesWayToOutliers) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 32;
  const size_t n = 8000, k = 10;
  auto data = ManifoldVectors(n, dim, 5, 51);
  for (size_t r : {size_t{100}, size_t{5000}}) {  // one in each batch
    for (uint32_t j = 0; j < dim; j++) data[r * dim + j] = 1000.0f;
  }
  auto queries = ManifoldVectors(200, dim, 5, 52);
  auto truth = ExactTopK(data, queries, dim, k, false);
  float recall[2];
  for (int int8 = 0; int8 < 2; int8++) {
    auto meta = MakeMeta(dim, MetricType::kL2Distance, int8 == 1);
    auto path = TempPath("outliers");
    EXPECT_FALSE(Build(meta, data, dim, 4000, path)) << "8-bit distances used";
    recall[int8] = Recall(meta, path, queries, dim, k, truth, /*ef_search=*/10);
    std::remove(path.c_str());
  }
  EXPECT_GE(recall[1], recall[0] - 0.02f) << "float " << recall[0] << " int8 " << recall[1];
  printf("outliers: recall@10 float build %.4f, int8 build %.4f\n", recall[0], recall[1]);
}

// Rows of 1200 values told apart by one large value each: less than 0.1% of all values, but not
// outliers, as every row has one. The 8-bit range has to hold them; without them all rows encode
// alike.
TEST_F(HnswBuildStorageTest, Int8RangeKeepsTheLargeValueEachRowHas) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 1200;
  const size_t n = 4000, nq = 100, k = 10;
  std::mt19937 rng(71);
  std::normal_distribution<float> noise(0.0f, 0.01f);
  std::vector<float> data((n + nq) * dim);
  for (auto& x : data) x = noise(rng);
  for (size_t i = 0; i < n + nq; i++) data[i * dim + rng() % 128] += 1.0f;
  const std::vector<float> queries(data.begin() + n * dim, data.end());
  data.resize(n * dim);
  auto truth = ExactTopK(data, queries, dim, k, false);
  float recall[2];
  for (int int8 = 0; int8 < 2; int8++) {
    auto meta = MakeMeta(dim, MetricType::kL2Distance, int8 == 1);
    auto path = TempPath("rare");
    EXPECT_EQ(Build(meta, data, dim, 2000, path), int8 == 1);
    recall[int8] = Recall(meta, path, queries, dim, k, truth);
    std::remove(path.c_str());
  }
  EXPECT_GE(recall[1], recall[0] - 0.05f) << "float " << recall[0] << " int8 " << recall[1];
  printf("one large value per row: recall@10 float build %.4f, int8 build %.4f\n", recall[0],
         recall[1]);
}

// Rows that differ by far less than the range they need, here for a coordinate they share: a code
// step or two apart, the build would link them by rounding. It goes on with float distances.
TEST_F(HnswBuildStorageTest, Int8BuildGivesWayWhenItsCodesAreTooCoarse) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 32;
  const size_t n = 6000, k = 10;
  auto data = ManifoldVectors(n, dim, 5, 91);
  auto queries = ManifoldVectors(200, dim, 5, 92);
  for (float shared : {10.0f, 5000.0f}) {
    SCOPED_TRACE(shared);
    for (auto* v : {&data, &queries}) {
      for (size_t i = 0; i < v->size(); i += dim) (*v)[i] = shared;
    }
    auto truth = ExactTopK(data, queries, dim, k, false);
    auto meta = MakeMeta(dim, MetricType::kL2Distance, /*int8_build=*/true);
    auto path = TempPath("coarse");
    EXPECT_EQ(Build(meta, data, dim, 2000, path), shared == 10.0f) << "8-bit distances used";
    EXPECT_GE(Recall(meta, path, queries, dim, k, truth, /*ef_search=*/10), 0.9f);
    // The directions of such rows are as close together.
    meta = MakeMeta(dim, MetricType::kInnerProduct, /*int8_build=*/true);
    EXPECT_EQ(Build(meta, data, dim, 2000, path), shared == 10.0f) << "8-bit products used";
    std::remove(path.c_str());
  }
}

// One value of every row has a range far wider than the others: rows drawn at random are many code
// steps apart by it, but near rows, which only the other values tell apart, encode alike. The build
// goes on with float distances, also for the directions of such rows, which are close together.
TEST_F(HnswBuildStorageTest, Int8BuildGivesWayToOneWideValue) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  struct Case {
    MetricType metric;
    const char* cosine_backend = "l2";
  };
  const uint32_t dim = 32;
  const size_t n = 20000, k = 10;
  auto data = ManifoldVectors(n, dim, 5, 95);
  auto queries = ManifoldVectors(200, dim, 5, 96);
  std::mt19937 rng(97);
  std::uniform_real_distribution<float> wide(1000.0f, 5000.0f);
  for (auto* v : {&data, &queries}) {
    for (size_t i = 0; i < v->size(); i += dim) (*v)[i] = wide(rng);
  }
  for (Case c : {Case{MetricType::kL2Distance}, Case{MetricType::kCosineSimilarity},
                 Case{MetricType::kCosineSimilarity, "inner_product"},
                 Case{MetricType::kInnerProduct}}) {
    SCOPED_TRACE(std::to_string(static_cast<int>(c.metric)) + " " + c.cosine_backend);
    const bool cosine = c.metric == MetricType::kCosineSimilarity;
    auto truth =
        ExactTopK(data, queries, dim, k, cosine, nullptr, c.metric == MetricType::kInnerProduct);
    float recall[2];
    for (int int8 = 0; int8 < 2; int8++) {
      auto meta = MakeMeta(dim, c.metric, int8 == 1);
      meta.index_writer_options()["cosine_backend"] = c.cosine_backend;
      auto path = TempPath("wide");
      EXPECT_FALSE(Build(meta, data, dim, 8000, path)) << "8-bit distances used";
      recall[int8] = Recall(meta, path, queries, dim, k, truth);
      std::remove(path.c_str());
    }
    EXPECT_GE(recall[1], recall[0] - 0.05f) << "float " << recall[0] << " int8 " << recall[1];
    printf("one wide value, metric %d %s: recall@10 float build %.4f, int8 build %.4f\n",
           static_cast<int>(c.metric), c.cosine_backend, recall[0], recall[1]);
  }
}

// Values so small that the square of a code step is no normal float: the build distances must
// still tell near rows from far ones.
TEST_F(HnswBuildStorageTest, Int8BuildWorksOnTinyValues) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 32;
  const size_t n = 6000, k = 10;
  for (float scale : {1e-15f, 1e-18f, 1e-19f}) {
    SCOPED_TRACE(scale);
    auto data = ManifoldVectors(n, dim, 5, 81);
    auto queries = ManifoldVectors(200, dim, 5, 82);
    for (auto* v : {&data, &queries}) {
      for (auto& x : *v) x *= scale;
    }
    auto truth = ExactTopK(data, queries, dim, k, false);
    float recall[2];
    for (int int8 = 0; int8 < 2; int8++) {
      auto meta = MakeMeta(dim, MetricType::kL2Distance, int8 == 1);
      auto path = TempPath("tiny");
      EXPECT_EQ(Build(meta, data, dim, 3000, path), int8 == 1);
      recall[int8] = Recall(meta, path, queries, dim, k, truth, /*ef_search=*/10);
      std::remove(path.c_str());
    }
    EXPECT_GE(recall[0], 0.8f) << "float build";
    EXPECT_GE(recall[1], recall[0] - 0.02f) << "float " << recall[0] << " int8 " << recall[1];
    printf("values x %g: recall@10 float build %.4f, int8 build %.4f\n", scale, recall[0],
           recall[1]);
  }
}

// A non-finite value turns the 8-bit build off for the rest of the build instead of reaching the
// codes: what was built so far stays, later batches use float distances, the 8-bit copy is released
// and every row is still found.
TEST_F(HnswBuildStorageTest, Int8BuildFallsBackOnNonFinite) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 16;
  const size_t n = 3000;
  auto data = ManifoldVectors(n, dim, 5, 61);
  data[1500 * dim + 3] = INFINITY;  // second batch
  auto meta = MakeMeta(dim, MetricType::kL2Distance, /*int8_build=*/true);
  auto path = TempPath("nonfinite");
  auto accountant = std::make_shared<CountingAccountant>();
  EXPECT_TRUE(Build(meta, data, dim, 1000, path, nullptr, accountant));  // the first batch used it
  EXPECT_EQ(accountant->current.load(), 0);
  std::unique_ptr<faiss::Index> idx(faiss::read_index(path.c_str()));
  EXPECT_EQ(idx->ntotal, static_cast<faiss::idx_t>(n));
  std::vector<float> self(data.begin() + 1900 * dim, data.begin() + 2100 * dim);
  std::vector<int64_t> truth(200);
  std::iota(truth.begin(), truth.end(), 1900);
  EXPECT_GE(Recall(meta, path, self, dim, 1, truth), 0.95f);
  std::remove(path.c_str());
}

// By inner product a length beyond a float ends the 8-bit build as a non-finite value does.
TEST_F(HnswBuildStorageTest, Int8InnerProductBuildFallsBackOnNonFinite) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  const uint32_t dim = 16;
  const size_t n = 3000;
  for (float bad : {INFINITY, NAN, 3e38f}) {
    SCOPED_TRACE(bad);
    auto data = ManifoldVectors(n, dim, 5, 61);
    std::fill_n(&data[1500 * dim], dim, bad);
    HnswBuildStorage storage(dim, faiss::METRIC_INNER_PRODUCT, nullptr, /*int8_build=*/true);
    storage.add(1000, data.data());
    std::unique_ptr<faiss::DistanceComputer> before(storage.get_distance_computer());
    before->set_query(storage.get_xb());
    const float* x = data.data();
    const float exact = faiss::fvec_inner_product(x, x + dim, dim);
    EXPECT_NE((*before)(1), exact) << "from codes";
    storage.add(2000, data.data() + 1000 * dim);
    std::unique_ptr<faiss::DistanceComputer> after(storage.get_distance_computer());
    after->set_query(storage.get_xb());
    EXPECT_FLOAT_EQ((*after)(1), exact) << "float again";
  }
}

// Without room for the 8-bit copy, at the start or when it has to grow, the build goes on in float
// with every row, and all that was charged is released.
TEST_F(HnswBuildStorageTest, Int8BuildGoesOnInFloatWithoutRoomForItsCopy) {
  if (!HnswBuildStorage::Int8BuildSupported()) {
    GTEST_SKIP() << "this CPU has no 8-bit distance kernel, so the build stays float";
  }
  struct FailingAccountant : CountingAccountant {
    FailingAccountant(int nth, bool check) : fail_at(nth), by_check(check) {}
    void Charge(int64_t bytes) override {
      if (++charges == fail_at) {
        T_CHECK(!by_check) << "no memory";  // as when the memory itself is refused
        throw std::runtime_error("no memory");
      }
      CountingAccountant::Charge(bytes);
    }
    int fail_at, charges = 0;
    bool by_check;
  };
  const uint32_t dim = 16;
  const size_t n = 9000, k = 10;
  const auto data = ManifoldVectors(n, dim, 5, 71);
  const auto queries = ManifoldVectors(100, dim, 5, 72);
  for (MetricType metric : {MetricType::kL2Distance, MetricType::kInnerProduct}) {
    const bool inner_product = metric == MetricType::kInnerProduct;
    const auto truth = ExactTopK(data, queries, dim, k, false, nullptr, inner_product);
    const auto plain_path = TempPath("room");
    const auto plain = MakeMeta(dim, metric, /*int8_build=*/false);
    Build(plain, data, dim, 3000, plain_path);
    const float recall = Recall(plain, plain_path, queries, dim, k, truth);
    std::remove(plain_path.c_str());
    // Charges alternate: the rows, then their 8-bit copy.
    for (auto [nth, check] : {std::pair(2, false), std::pair(4, false), std::pair(4, true)}) {
      SCOPED_TRACE(std::to_string(static_cast<int>(metric)) + " charge " + std::to_string(nth) +
                   (check ? " fails a check" : " throws"));
      const auto meta = MakeMeta(dim, metric, /*int8_build=*/true);
      const auto path = TempPath("no_room");
      const auto accountant = std::make_shared<FailingAccountant>(nth, check);
      EXPECT_EQ(Build(meta, data, dim, 3000, path, nullptr, accountant), nth > 2);
      EXPECT_GE(accountant->charges, nth);
      EXPECT_EQ(accountant->current.load(), 0);
      std::unique_ptr<faiss::Index> index(faiss::read_index(path.c_str()));
      EXPECT_EQ(index->ntotal, static_cast<faiss::idx_t>(n));
      EXPECT_GE(Recall(meta, path, queries, dim, k, truth), recall - 0.02f) << "float " << recall;
      std::remove(path.c_str());
    }
  }
}

// Every SIMD kernel this CPU has must give the scalar result exactly: tails of every width, codes
// at 0 and 255, and dimensions past the 8192-dim point where the int32 lanes are folded. At the
// last one a 32-bit lane that was never folded overflows.
TEST_F(HnswBuildStorageTest, Int8KernelsMatchScalar) {
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> byte(0, 255);
  for (size_t d : {1, 15, 16, 17, 31, 32, 33, 37, 48, 56, 64, 768, 1000, 16391, 600017}) {
    std::vector<std::vector<uint8_t>> rows(5, std::vector<uint8_t>(d));
    for (auto& r : rows)
      for (auto& x : r) x = static_cast<uint8_t>(byte(rng));
    std::fill(rows[1].begin(), rows[1].end(),
              255);  // largest per-dimension term against rows[0]...
    std::fill(rows[0].begin(), rows[0].begin() + (d > 100000 ? d : d / 2), 0);
    const uint8_t* y[4] = {rows[1].data(), rows[2].data(), rows[3].data(), rows[4].data()};
    int64_t want_one, want_four[4];
    ASSERT_TRUE(
        hnsw_build_internal::L2U8WithLevel("scalar", rows[0].data(), y, d, &want_one, want_four));
    for (const char* level : {"avx2", "avx512", "neon", "dotprod"}) {
      int64_t one, four[4];
      if (!hnsw_build_internal::L2U8WithLevel(level, rows[0].data(), y, d, &one, four)) continue;
      SCOPED_TRACE(std::string(level) + " d=" + std::to_string(d));
      EXPECT_EQ(one, want_one);
      for (int k = 0; k < 4; k++) EXPECT_EQ(four[k], want_four[k]);
    }
  }
}

#if defined(__aarch64__) && defined(__linux__)
// The kernel test above skips a level this CPU lacks, so a check that wrongly said no would go
// unseen. NEON is on every arm64 CPU; the dot products are where the kernel lists them.
TEST_F(HnswBuildStorageTest, Arm64KernelsFollowTheCpu) {
  std::ifstream cpuinfo("/proc/cpuinfo");
  std::string line;
  while (std::getline(cpuinfo, line) && line.rfind("Features", 0) != 0) {
  }
  if (line.rfind("Features", 0) != 0) GTEST_SKIP() << "no feature list in /proc/cpuinfo";
  const uint8_t x[16] = {1}, *y[4] = {x, x, x, x};
  int64_t one, four[4];
  EXPECT_TRUE(hnsw_build_internal::L2U8WithLevel("neon", x, y, 16, &one, four));
  EXPECT_EQ(hnsw_build_internal::L2U8WithLevel("dotprod", x, y, 16, &one, four),
            (line + " ").find(" asimddp ") != std::string::npos);
}
#endif

// Without custom row ids the rows go below the L2Norm transform only, with no IDMap. Two flushes
// with nothing built in between (threshold 0), the first batch given as variable-length arrays,
// must still give faiss's graph for the same two batches.
TEST_F(HnswBuildStorageTest, SameIndexWithoutRowIdsAcrossFlushes) {
  OmpThreads one(1);
  const uint32_t dim = 32;
  const size_t n = 6000, half = n / 2;
  auto data = ClusteredVectors(n, dim, 11);
  auto meta = MakeMeta(dim, MetricType::kCosineSimilarity, /*int8_build=*/false);
  auto path = TempPath("noids");
  {
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->SetFlushThresholdRows(0);
    builder->Open(path);
    std::vector<uint32_t> offsets(half + 1);
    for (size_t i = 0; i <= half; i++) offsets[i] = static_cast<uint32_t>(i * dim);
    VlArraySeqView vl{.data = reinterpret_cast<const uint8_t*>(data.data()),
                      .offsets = offsets.data(),
                      .size = static_cast<uint32_t>(half),
                      .elem_type = PrimitiveType::kFloatType};
    builder->Add({vl});
    builder->Flush();
    builder->Add({View(data, half, n - half, dim)});
    builder->Flush();
    builder->Close();
  }
  std::unique_ptr<faiss::Index> got(faiss::read_index(path.c_str()));

  VectorIndexCommonParams cp;
  cp.dim = dim;
  cp.metric_type = static_cast<int>(MetricType::kCosineSimilarity);
  cp.is_vector_normed = false;
  FaissHnswIndexParams hp;
  hp.M = 16;
  auto repr = faiss_util::GetHnswRepr(cp, hp, /*use_custom_rowid=*/false);
  std::unique_ptr<faiss::Index> ref(faiss::index_factory(dim, repr.c_str(), faiss::METRIC_L2));
  auto [ref_ids, ref_tr, ref_hnsw] = faiss_util::UnpackHnswMutable(ref.get());
  ref_hnsw->hnsw.efConstruction = 40;
  ref->add(half, data.data());
  ref->add(n - half, data.data() + half * dim);

  auto [got_ids, got_tr, got_hnsw] = faiss_util::UnpackHnswMutable(got.get());
  ASSERT_EQ(got_ids, nullptr);
  ASSERT_NE(got_tr, nullptr);
  EXPECT_EQ(got->ntotal, static_cast<faiss::idx_t>(n));
  EXPECT_EQ(got_tr->ntotal, static_cast<faiss::idx_t>(n));
  EXPECT_EQ(got_hnsw->hnsw.levels, ref_hnsw->hnsw.levels);
  EXPECT_EQ(got_hnsw->hnsw.offsets, ref_hnsw->hnsw.offsets);
  const auto& gn = got_hnsw->hnsw.neighbors;
  const auto& rn = ref_hnsw->hnsw.neighbors;
  ASSERT_EQ(gn.size(), rn.size());
  EXPECT_TRUE(std::equal(gn.data(), gn.data() + gn.size(), rn.data()));
  EXPECT_EQ(got_hnsw->hnsw.entry_point, ref_hnsw->hnsw.entry_point);
  auto* got_flat = dynamic_cast<faiss::IndexFlat*>(got_hnsw->storage);
  auto* ref_flat = dynamic_cast<faiss::IndexFlat*>(ref_hnsw->storage);
  ASSERT_NE(got_flat, nullptr);
  ASSERT_EQ(got_flat->codes.size(), ref_flat->codes.size());
  EXPECT_EQ(0, memcmp(got_flat->codes.data(), ref_flat->codes.data(), ref_flat->codes.size()));
  std::remove(path.c_str());
}

// FinishBuild returns the spare capacity, keeps the rows, and later rows grow the block again.
TEST_F(HnswBuildStorageTest, StorageTrimmedAfterBuild) {
  const uint32_t dim = 16;
  const size_t n = 5000;
  auto data = ClusteredVectors(n + 10, dim, 5);
  const int64_t page = sysconf(_SC_PAGESIZE);
  for (bool mapped : {false, true}) {
    SCOPED_TRACE(mapped ? "mapped" : "heap");
    auto accountant = std::make_shared<CountingAccountant>();
    HnswBuildStorage storage(dim, faiss::METRIC_L2, mapped ? accountant : nullptr,
                             /*int8_build=*/false);
    for (size_t i = 0; i < n; i++) memcpy(storage.StageRow(), data.data() + i * dim, dim * 4);
    storage.add(n, storage.staged_data());
    EXPECT_GT(storage.capacity(), n);
    storage.FinishBuild();
    EXPECT_EQ(storage.capacity(), n);
    if (mapped) {
      const int64_t bytes = static_cast<int64_t>(n) * dim * 4;
      EXPECT_EQ(accountant->current.load(), (bytes + page - 1) / page * page);
    }
    std::vector<float> row(dim);
    storage.reconstruct(n - 1, row.data());
    EXPECT_EQ(0, memcmp(row.data(), data.data() + (n - 1) * dim, dim * 4));

    for (size_t i = n; i < n + 10; i++) memcpy(storage.StageRow(), data.data() + i * dim, dim * 4);
    storage.add(10, storage.staged_data());
    EXPECT_EQ(storage.ntotal, static_cast<faiss::idx_t>(n + 10));
    storage.reconstruct(0, row.data());
    EXPECT_EQ(0, memcmp(row.data(), data.data(), dim * 4));
    storage.reconstruct(n + 9, row.data());
    EXPECT_EQ(0, memcmp(row.data(), data.data() + (n + 9) * dim, dim * 4));
  }
}

// The codes are a view, so faiss's in-place resizes must fail as an exception, not an abort.
TEST_F(HnswBuildStorageTest, InPlaceResizeThrows) {
  const uint32_t dim = 8;
  auto data = ClusteredVectors(100, dim, 3);
  HnswBuildStorage storage(dim, faiss::METRIC_L2, nullptr, /*int8_build=*/false);
  storage.add(100, data.data());
  faiss::IDSelectorRange first(0, 1);
  EXPECT_THROW(storage.remove_ids(first), faiss::FaissException);
  faiss::IndexFlatL2 other(dim);
  other.add(10, data.data());
  EXPECT_THROW(storage.merge_from(other), faiss::FaissException);
  std::vector<uint8_t> codes(dim * sizeof(float));
  EXPECT_THROW(storage.add_sa_codes(1, codes.data(), nullptr), faiss::FaissException);
  EXPECT_EQ(storage.ntotal, 100);
}

// Flush after Close fails before it builds the staged rows into the graph.
TEST_F(HnswBuildStorageTest, FlushAfterCloseLeavesIndexAlone) {
  const uint32_t dim = 16;
  auto data = ClusteredVectors(500, dim, 9);
  auto meta = MakeMeta(dim, MetricType::kL2Distance, /*int8_build=*/false);
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->SetFlushThresholdRows(0);
  builder->Open();
  builder->Add({View(data, 0, 500, dim)});
  builder->Close();
  EXPECT_ANY_THROW(builder->Flush());
  EXPECT_EQ(static_cast<faiss::Index*>(builder->index_ref()->index_raw())->ntotal, 0);
}

// An allocation failing part way through an Add leaves every staged row with its id, so the rows
// that made it in are built and found under their own ids.
TEST_F(HnswBuildStorageTest, FailedGrowthKeepsRowsAndIdsInStep) {
  struct FailingAccountant : CountingAccountant {
    void Charge(int64_t bytes) override {
      if (++charges == 2) throw std::runtime_error("no memory");
      CountingAccountant::Charge(bytes);
    }
    int charges = 0;
  };
  const uint32_t dim = 16, k = 1;
  const size_t n = 6000;
  auto data = ClusteredVectors(n, dim, 17);
  auto meta = MakeMeta(dim, MetricType::kL2Distance, /*int8_build=*/false);
  auto path = TempPath("failed_growth");
  auto accountant = std::make_shared<FailingAccountant>();
  auto builder = IndexFactory::CreateBuilderFromMeta(meta);
  builder->SetFlushThresholdRows(0);
  builder->SetMemoryAccountant(accountant);
  builder->EnableCustomRowId();
  builder->Open(path);
  std::vector<int64_t> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  // The first mapping holds 4096 rows; growing it fails.
  EXPECT_ANY_THROW(builder->Add({View(data, 0, n, dim)}, ids.data()));
  builder->Flush();
  builder->Close();

  std::unique_ptr<faiss::Index> idx(faiss::read_index(path.c_str()));
  auto [id_map, tr, hnsw] = faiss_util::UnpackHnswMutable(idx.get());
  ASSERT_NE(id_map, nullptr);
  const size_t built = idx->ntotal;
  EXPECT_EQ(built, 4096u);
  EXPECT_EQ(id_map->id_map.size(), built);
  std::vector<float> self(data.begin(), data.begin() + 100 * dim);
  std::vector<int64_t> truth(100);
  std::iota(truth.begin(), truth.end(), 0);
  EXPECT_GE(Recall(meta, path, self, dim, k, truth), 0.95f);
  std::remove(path.c_str());
}

namespace {

struct QuantizerCase {
  const char* name;
  ScalarQuantizerType type;
  const char* faiss_storage;  // factory suffix faiss's own build uses
};

const QuantizerCase kQuantizers[] = {
    {"SQ8", ScalarQuantizerType::kSQ8, "SQ8"},
    {"SQ4", ScalarQuantizerType::kSQ4, "SQ4"},
    {"PQ8x4", ScalarQuantizerType::kPQ, "PQ8x4np"},
};

IndexMeta QuantizedMeta(uint32_t dim, MetricType metric, const QuantizerCase& q) {
  auto meta = MakeMeta(dim, metric, /*int8_build=*/true);
  meta.index_params()["quantizer"] = static_cast<int>(q.type);
  if (q.type == ScalarQuantizerType::kPQ) {
    meta.index_params()["m_pq"] = 8;
    meta.index_params()["nbits_pq"] = 4;
  }
  return meta;
}

// The same index as faiss builds it, which is what the buffered path did: train on all the rows,
// then add them, the graph built on quantized distances.
void FaissQuantizedBuild(const std::vector<float>& data, uint32_t dim, MetricType metric,
                         const QuantizerCase& q, const std::string& path) {
  const size_t n = data.size() / dim;
  const std::string desc = std::string("IDMap,") +
                           (metric == MetricType::kCosineSimilarity ? "L2Norm," : "") + "HNSW16," +
                           q.faiss_storage;
  std::unique_ptr<faiss::Index> index(faiss::index_factory(dim, desc.c_str(), faiss::METRIC_L2));
  auto [id_map, transform, hnsw] = faiss_util::UnpackHnswMutable(index.get());
  hnsw->hnsw.efConstruction = 40;
  hnsw->hnsw.efSearch = 64;
  std::vector<int64_t> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  index->train(n, data.data());
  index->add_with_ids(n, data.data(), ids.data());
  faiss::write_index(index.get(), path.c_str());
}

void ExpectQuantizedIndex(const std::string& path, const QuantizerCase& q, size_t n) {
  std::unique_ptr<faiss::Index> index(faiss::read_index(path.c_str()));
  auto [id_map, transform, hnsw] = faiss_util::UnpackHnswMutable(index.get());
  ASSERT_NE(id_map, nullptr);
  if (q.type == ScalarQuantizerType::kPQ) {
    EXPECT_NE(dynamic_cast<faiss::IndexHNSWPQ*>(hnsw), nullptr);
    EXPECT_NE(dynamic_cast<faiss::IndexPQ*>(hnsw->storage), nullptr);
  } else {
    EXPECT_NE(dynamic_cast<faiss::IndexHNSWSQ*>(hnsw), nullptr);
    EXPECT_NE(dynamic_cast<faiss::IndexScalarQuantizer*>(hnsw->storage), nullptr);
  }
  EXPECT_TRUE(id_map->is_trained);
  EXPECT_TRUE(hnsw->is_trained);
  EXPECT_TRUE(hnsw->storage->is_trained);
  if (transform != nullptr) EXPECT_TRUE(transform->is_trained);
  EXPECT_EQ(static_cast<size_t>(hnsw->storage->ntotal), n);
  EXPECT_EQ(static_cast<size_t>(hnsw->ntotal), n);
  std::vector<int64_t> want(n);
  std::iota(want.begin(), want.end(), 0);
  EXPECT_EQ(std::vector<int64_t>(id_map->id_map.begin(), id_map->id_map.end()), want);
}

// The index file as faiss writes it again, so files from different writers compare by content.
std::vector<uint8_t> Serialized(const std::string& path) {
  std::unique_ptr<faiss::Index> index(faiss::read_index(path.c_str()));
  faiss::VectorIOWriter out;
  faiss::write_index(index.get(), &out);
  return out.data;
}

}  // namespace

// SQ stages its rows and builds as faiss does, so with one thread the index is faiss's own, byte
// for byte. PQ builds its graph on the staged rows and encodes them at Flush; recall is at least
// that of the graph faiss prunes on PQ's code-to-code table. Both are the faiss HNSWSQ/HNSWPQ,
// every wrapper trained.
TEST_F(HnswBuildStorageTest, QuantizedIndexAsFaissBuildsIt) {
  OmpThreads threads(1);
  const uint32_t dim = 32, n = 6000, nq = 200, k = 10;
  auto data = ClusteredVectors(n, dim, 31);
  auto queries = ClusteredVectors(nq, dim, 32);
  for (auto metric : {MetricType::kL2Distance, MetricType::kCosineSimilarity}) {
    const auto truth = ExactTopK(data, queries, dim, k, metric == MetricType::kCosineSimilarity);
    for (const auto& q : kQuantizers) {
      SCOPED_TRACE(std::string(q.name) + (metric == MetricType::kL2Distance ? " l2" : " cosine"));
      auto meta = QuantizedMeta(dim, metric, q);
      const std::string staged = TempPath("quant_staged"), native = TempPath("quant_native");
      Build(meta, data, dim, /*flush_rows=*/2500, staged);
      FaissQuantizedBuild(data, dim, metric, q, native);
      ExpectQuantizedIndex(staged, q, n);
      // PQ builds its graph on the rows; SQ8 and SQ4 on their codes through the folded kernels,
      // faiss' distances up to rounding, so a tie may link differently.
      if (q.type == ScalarQuantizerType::kPQ || q.type == ScalarQuantizerType::kSQ8 ||
          q.type == ScalarQuantizerType::kSQ4) {
        EXPECT_GE(Recall(meta, staged, queries, dim, k, truth),
                  Recall(meta, native, queries, dim, k, truth) - 0.02f);
      } else {
        EXPECT_TRUE(Serialized(staged) == Serialized(native));
      }
      std::remove(staged.c_str());
      std::remove(native.c_str());
    }
  }
}

// Rows added after the first Flush go straight into the trained quantized storage, as they did
// before, and a second Flush writes them all; recall stays at least that of faiss's own build.
TEST_F(HnswBuildStorageTest, QuantizedRowsAfterFlushGoStraightIn) {
  const uint32_t dim = 32, n = 4000, k = 10;
  auto data = ClusteredVectors(n, dim, 33);
  for (const auto& q : kQuantizers) {
    SCOPED_TRACE(q.name);
    auto meta = QuantizedMeta(dim, MetricType::kL2Distance, q);
    const std::string path = TempPath("quant_two_flushes");
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->EnableCustomRowId();
    builder->Open(path);
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    builder->Add({View(data, 0, n / 2, dim)}, ids.data());
    builder->Flush();
    builder->Add({View(data, n / 2, n / 2, dim)}, ids.data() + n / 2);
    builder->Flush();
    builder->Close();
    ExpectQuantizedIndex(path, q, n);
    const std::string native = TempPath("quant_two_flushes_native");
    FaissQuantizedBuild(data, dim, MetricType::kL2Distance, q, native);
    const auto truth = ExactTopK(data, data, dim, k, false);
    const float two_flushes = Recall(meta, path, data, dim, k, truth);
    const float native_recall = Recall(meta, native, data, dim, k, truth);
    EXPECT_GE(two_flushes, native_recall - 0.02f);
    std::remove(path.c_str());
    std::remove(native.c_str());
  }
}

// The float rows are charged while they are staged and released once they are encoded.
TEST_F(HnswBuildStorageTest, QuantizedFloatRowsReleasedAtFlush) {
  const uint32_t dim = 32, n = 6000;
  auto data = ClusteredVectors(n, dim, 34);
  for (const auto& q : kQuantizers) {
    SCOPED_TRACE(q.name);
    auto accountant = std::make_shared<CountingAccountant>();
    const std::string path = TempPath("quant_accountant");
    Build(QuantizedMeta(dim, MetricType::kL2Distance, q), data, dim, 2500, path, nullptr,
          accountant);
    EXPECT_GE(accountant->peak.load(), static_cast<int64_t>(n) * dim * sizeof(float));
    EXPECT_EQ(accountant->current.load(), 0);
    std::remove(path.c_str());
  }
}

// A first Flush with no rows leaves the quantizer untrained, as before; it trains at the Flush
// that has rows.
TEST_F(HnswBuildStorageTest, QuantizedEmptyFlushTrainsLater) {
  const uint32_t dim = 32, n = 3000;
  auto data = ClusteredVectors(n, dim, 35);
  for (const auto& q : kQuantizers) {
    SCOPED_TRACE(q.name);
    auto meta = QuantizedMeta(dim, MetricType::kL2Distance, q);
    const std::string path = TempPath("quant_empty_flush");
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->EnableCustomRowId();
    builder->Open(path);
    builder->Flush();
    {
      std::unique_ptr<faiss::Index> empty(faiss::read_index(path.c_str()));
      const auto [id_map, transform, hnsw] = faiss_util::UnpackHnswMutable(empty.get());
      EXPECT_FALSE(id_map->is_trained || hnsw->is_trained || hnsw->storage->is_trained);
    }
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    builder->Add({View(data, 0, n, dim)}, ids.data());
    builder->Flush();
    builder->Close();
    ExpectQuantizedIndex(path, q, n);
    std::remove(path.c_str());
  }
}

}  // namespace tenann
