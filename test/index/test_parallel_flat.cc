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

#include <omp.h>

#include <memory>
#include <random>
#include <vector>

#include "faiss/IndexFlat.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/impl/FaissException.h"
#include "faiss/impl/io.h"
#include "faiss/index_io.h"
#include "gtest/gtest.h"
#include "tenann/builder/index_builder.h"
#include "tenann/factory/index_factory.h"
#include "tenann/index/internal/parallel_flat.h"
#include "tenann/store/index_meta.h"

namespace tenann {

namespace {

constexpr int kDim = 64;

std::vector<float> RandomRows(size_t n, int seed, int dim = kDim) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal;
  std::vector<float> x(n * dim);
  for (auto& v : x) v = normal(rng);
  return x;
}

std::vector<uint8_t> Serialize(const faiss::Index& index) {
  faiss::VectorIOWriter w;
  faiss::write_index(&index, &w);
  return w.data;
}

class ParallelSearchFlatTest : public ::testing::Test {
 protected:
  void SetUp() override { saved_threads_ = omp_get_max_threads(); }
  void TearDown() override { omp_set_num_threads(saved_threads_); }

  int saved_threads_ = 1;
};

}  // namespace

// Split over any number of threads, the search returns what IndexFlat's does, to the bit, whatever kernel
// BLAS picks for the CPU (run with OPENBLAS_CORETYPE=Haswell to check the AVX2 kernels on an AVX-512 host).
// d 16 takes faiss's fused k = 1 kernel and needs two query blocks per thread to stay above the BLAS
// threshold; 20000 queries end in a large partial block, 24583 in a 7-row one.
TEST_F(ParallelSearchFlatTest, SearchMatchesIndexFlat) {
  const size_t nb = 1000;
  for (int dim : {16, 64, 100}) {
    const auto xb = RandomRows(nb, 1, dim);
    for (size_t nq : {20000, 24583}) {
      const auto xq = RandomRows(nq, 2, dim);
      for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        faiss::IndexFlat plain(dim, metric);
        ParallelSearchFlat split(dim, metric);
        plain.add(nb, xb.data());
        split.add(nb, xb.data());
        for (int k : {1, 10}) {
          std::vector<float> d0(nq * k), d1(nq * k);
          std::vector<faiss::idx_t> l0(nq * k), l1(nq * k);
          omp_set_num_threads(saved_threads_);
          plain.search(nq, xq.data(), k, d0.data(), l0.data());
          for (int threads : {1, 3, 8}) {
            SCOPED_TRACE(testing::Message() << "dim " << dim << " nq " << nq << " metric " << metric << " k " << k
                                            << " threads " << threads);
            omp_set_num_threads(threads);
            split.search(nq, xq.data(), k, d1.data(), l1.data());
            EXPECT_EQ(l0, l1);
            EXPECT_EQ(d0, d1);
          }
        }
      }
    }
  }
}

// Called inside a parallel region, it searches on the calling thread alone.
TEST_F(ParallelSearchFlatTest, SearchInsideParallelRegion) {
  const size_t nb = 500, nq = 16384;
  const auto xb = RandomRows(nb, 3), xq = RandomRows(nq, 4);
  faiss::IndexFlat plain(kDim, faiss::METRIC_L2);
  ParallelSearchFlat split(kDim, faiss::METRIC_L2);
  plain.add(nb, xb.data());
  split.add(nb, xb.data());
  std::vector<float> d0(nq), d1(nq);
  std::vector<faiss::idx_t> l0(nq), l1(nq);
  plain.search(nq, xq.data(), 1, d0.data(), l0.data());
  omp_set_num_threads(8);
#pragma omp parallel num_threads(2)
  {
    const size_t half = nq / 2, i0 = omp_get_thread_num() * half;
    split.search(half, xq.data() + i0 * kDim, 1, d1.data() + i0, l1.data() + i0);
  }
  EXPECT_EQ(l0, l1);
  EXPECT_EQ(d0, d1);
}

// An exception thrown on any of the threads reaches the caller, as IndexFlat's does, instead of ending the
// process at the edge of the parallel region.
TEST_F(ParallelSearchFlatTest, SearchThrowsToTheCaller) {
  struct AlwaysInterrupt : faiss::InterruptCallback {
    bool want_interrupt() override { return true; }
  };
  const size_t nb = 500, nq = 32768;
  const int k = 10;
  const auto xb = RandomRows(nb, 6), xq = RandomRows(nq, 7);
  ParallelSearchFlat split(kDim, faiss::METRIC_L2);
  split.add(nb, xb.data());
  std::vector<float> dis(nq * k);
  std::vector<faiss::idx_t> labels(nq * k);
  omp_set_num_threads(8);
  faiss::InterruptCallback::instance = std::make_unique<AlwaysInterrupt>();
  EXPECT_THROW(split.search(nq, xq.data(), k, dis.data(), labels.data()), faiss::FaissException);
  faiss::InterruptCallback::clear_instance();
  EXPECT_NO_THROW(split.search(nq, xq.data(), k, dis.data(), labels.data()));
}

// The IVF-PQ and IVF-SQ builders use it as their quantizer. The results are the same without it, only slower,
// so no other test would notice.
TEST_F(ParallelSearchFlatTest, IvfBuildersUseIt) {
  IndexMeta meta;
  meta.SetMetaVersion(0);
  meta.SetIndexFamily(IndexFamily::kVectorIndex);
  meta.common_params()["dim"] = kDim;
  meta.common_params()["metric_type"] = MetricType::kL2Distance;
  meta.index_params()["nlist"] = 16;
  meta.index_params()["nbits"] = 8;
  meta.index_params()["M"] = 8;
  for (auto type : {IndexType::kFaissIvfPq, IndexType::kFaissIvfSq}) {
    SCOPED_TRACE(type);
    meta.SetIndexType(type);
    auto builder = IndexFactory::CreateBuilderFromMeta(meta);
    builder->Open();
    auto* ivf = dynamic_cast<faiss::IndexIVF*>(static_cast<faiss::Index*>(builder->index_ref()->index_raw()));
    ASSERT_NE(ivf, nullptr);
    EXPECT_NE(dynamic_cast<ParallelSearchFlat*>(ivf->quantizer), nullptr);
  }
}

// As the quantizer of an IVF index, it trains and fills the same index as IndexFlat, written byte for
// byte the same: Lloyd k-means in L2, spherical k-means for inner product.
TEST_F(ParallelSearchFlatTest, IvfIndexSameAsWithIndexFlat) {
  const size_t nlist = 256, n = nlist * 64;
  const auto x = RandomRows(n, 5);
  omp_set_num_threads(8);
  for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
    SCOPED_TRACE(metric);
    auto build = [&](faiss::IndexFlat* quantizer) {
      auto ivf = std::make_unique<faiss::IndexIVFScalarQuantizer>(quantizer, kDim, nlist,
                                                                   faiss::ScalarQuantizer::QT_8bit, metric);
      ivf->own_fields = true;
      ivf->cp.spherical = metric == faiss::METRIC_INNER_PRODUCT;
      ivf->train(n, x.data());
      ivf->add(n, x.data());
      return ivf;
    };
    auto plain = build(new faiss::IndexFlat(kDim, metric));
    auto split = build(new ParallelSearchFlat(kDim, metric));
    EXPECT_EQ(Serialize(*plain), Serialize(*split));

    // Read back, the quantizer is faiss's own flat index, as it is for an index built without the split.
    faiss::VectorIOReader r;
    r.data = Serialize(*split);
    std::unique_ptr<faiss::Index> loaded(faiss::read_index(&r));
    auto* ivf = dynamic_cast<faiss::IndexIVF*>(loaded.get());
    ASSERT_NE(ivf, nullptr);
    EXPECT_NE(dynamic_cast<faiss::IndexFlat*>(ivf->quantizer), nullptr);
    EXPECT_EQ(dynamic_cast<ParallelSearchFlat*>(ivf->quantizer), nullptr);
  }
}

}  // namespace tenann
