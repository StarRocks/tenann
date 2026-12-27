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

// The PiPNN kernels of each instruction set against plain loops: encoding, block k-NN, center
// assignment, prune, candidate pool and sketch.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"
#include "tenann/index/internal/pipnn/int8_rows.h"

namespace tenann {
namespace pipnn {
namespace {

int64_t L2(const Rows8& r, int a, int b) {
  int64_t t = 0;
  for (size_t j = 0; j < r.stride; j++) {
    const int v = r.row(a)[j] - r.row(b)[j];
    t += v * v;
  }
  return t;
}

// The distance the block k-NN and the prune compare: L2 above, or the one of inner product once
// UseInnerProduct has set the terms.
int64_t PairDistance(const Rows8& r, int a, int b) {
  int64_t dot = 0;
  for (size_t j = 0; j < r.d; j++) dot += int(r.row(a)[j]) * int(r.row(b)[j]);
  return int64_t(r.pair_terms()[a]) + r.pair_terms()[b] - 2 * dot;
}

// Rows of uneven norms and code sums: a correction term that is wrong only shows where they differ.
std::vector<float> UnevenRows(size_t n, size_t d, std::mt19937* rng) {
  std::vector<float> x(n * d);
  std::normal_distribution<float> nd(0.3f, 1.f);
  for (size_t i = 0; i < n * d; i++) x[i] = nd(*rng) * (1 + (i / d) % 5);
  return x;
}

// The center of dimension j: the median (the lower of two) of the means of the chunks of
// kCenterChunkRows rows, each summed in double in row order.
float MedianOfChunkMeans(const std::vector<float>& x, size_t n, size_t d, size_t j) {
  std::vector<double> means;
  for (size_t begin = 0; begin < n; begin += kCenterChunkRows) {
    const size_t end = std::min(n, begin + kCenterChunkRows);
    double sum = 0;
    for (size_t i = begin; i < end; i++) sum += x[i * d + j];
    means.push_back(sum / (end - begin));
  }
  std::sort(means.begin(), means.end());
  return float(means[(means.size() - 1) / 2]);
}

// The range of the rows `ids` less their center, before its margin: without the rows that reach
// farthest, half of one in kClippedRowShare and one at least at either end, none of fewer than 5.
std::pair<float, float> RangeOfRows(const std::vector<float>& centered, size_t d,
                                    const std::vector<int32_t>& ids) {
  std::vector<float> low, high;
  for (int32_t i : ids) {
    const float* row = &centered[size_t(i) * d];
    low.push_back(*std::min_element(row, row + d));
    high.push_back(*std::max_element(row, row + d));
  }
  std::sort(low.begin(), low.end());
  std::sort(high.begin(), high.end());
  const size_t n = ids.size(), out = std::min(n / (2 * kClippedRowShare) + 1, (n - 1) / 4);
  return {low[out], high[n - 1 - out]};
}

std::vector<int32_t> AllRows(size_t n) {
  std::vector<int32_t> ids(n);
  for (size_t i = 0; i < n; i++) ids[i] = int32_t(i);
  return ids;
}

class PipnnInt8RowsTest : public ::testing::TestWithParam<const char*> {
 protected:
  void SetUp() override {
    k_ = KernelsFor(GetParam());
    if (k_ == nullptr) {
      GTEST_SKIP() << "NOT TESTED: this CPU has no " << GetParam() << ", so these kernels "
                   << "were not checked";
    }
  }

  Rows8 Encode(const std::vector<float>& x, size_t d) {
    Rows8 r;
    EXPECT_TRUE(EncodeRows(*k_, x.data(), x.size() / d, d, {}, 4, &r));
    return r;
  }

  Rows8 EncodeForInnerProduct(const std::vector<float>& x, size_t d) {
    Rows8 r = Encode(x, d);
    EXPECT_TRUE(UseInnerProduct(x.data(), 4, &r));
    return r;
  }

  const Int8Kernels* k_ = nullptr;
  std::mt19937 rng_{7};
  Scratch sc_;
};

TEST_P(PipnnInt8RowsTest, EncodeSpansWhatAllButTheFarthestRowsNeed) {
  const int top = k_->bits == 8 ? 127 : 63, bottom = k_->bits == 8 ? -128 : -63;
  for (size_t d : {1, 3, 4, 31, 32, 33, 100, 256, 960}) {
    for (bool bounded : {false, true}) {
      const size_t n = 700;
      std::vector<float> x = UnevenRows(n, d, &rng_);
      if (bounded) {
        for (auto& v : x) v = std::tanh(v);  // within [-1, 1], as the values of unit rows are
      }
      const Rows8 r = Encode(x, d);
      ASSERT_EQ(r.stride % 4, 0u);
      ASSERT_GE(r.stride, d);

      // The rows are coded less their center row, over the range of what is left.
      std::vector<float> centered(n * d);
      for (size_t j = 0; j < d; j++) {
        ASSERT_EQ(r.center[j], MedianOfChunkMeans(x, n, d, j)) << "d=" << d << " dim " << j;
        for (size_t i = 0; i < n; i++) centered[i * d + j] = x[i * d + j] - r.center[j];
      }
      auto [mn, mx] = RangeOfRows(centered, d, AllRows(n));
      const float margin = 0.05f * std::max(mx - mn, 1e-20f);
      mn -= margin;
      mx += margin;
      const float scale = (k_->bits == 8 ? 255.f : 126.f) / (mx - mn);
      const float mid = k_->bits == 8 ? mn + 128.f / scale : (mn + mx) / 2;
      EXPECT_FLOAT_EQ(r.inv_scale2, 1 / (scale * scale));
      size_t clipped_rows = 0;
      for (size_t i = 0; i < n; i++) {
        const float* row = &centered[i * d];
        clipped_rows +=
            *std::min_element(row, row + d) < mn || *std::max_element(row, row + d) > mx;
        int64_t sum = 0, norm = 0;
        for (size_t j = 0; j < r.stride; j++) {
          const int c = r.row(i)[j];
          if (j < d) {
            const float f =
                std::min(std::max((centered[i * d + j] - mid) * scale, float(bottom)), float(top));
            ASSERT_EQ(c, int(std::nearbyint(f))) << "d=" << d << " row " << i << " dim " << j;
          } else {
            ASSERT_EQ(c, 0) << "padding";
          }
          sum += c;
          norm += c * c;
        }
        ASSERT_EQ(r.sum[i], sum) << "d=" << d << " row " << i;
        ASSERT_EQ(r.norm[i], norm) << "d=" << d << " row " << i;
      }
      EXPECT_LE(clipped_rows, 4u);  // 2 of the 700 rows at either end, those within the margin not
    }
  }
}

// What tells wide rows apart can be one value of each: 1 in 1536 of all values, and none of them
// may be clipped. A row repeated many times counts once: 9 rows in 10 are copies of one row here,
// and the range is still that of the others.
TEST_P(PipnnInt8RowsTest, EncodeKeepsTheRareValuesThatTellRowsApart) {
  const size_t n = 2000, d = 1536;
  std::normal_distribution<float> noise(0.f, 0.01f);
  std::vector<float> x(n * d);
  for (auto& v : x) v = noise(rng_);
  for (size_t i = 0; i < n; i++) x[i * d + rng_() % 256] += (i % 2 ? 1.f : -1.f) * (1 + 0.001f * i);
  const Rows8 r = Encode(x, d);
  const float step = std::sqrt(r.inv_scale2);
  size_t off = 0;
  for (size_t i = 0; i < n; i += 7) {
    // The float distance to the next row and the one between the codes.
    double exact = 0;
    for (size_t j = 0; j < d; j++) {
      const double diff = x[i * d + j] - x[(i + 1) % n * d + j];
      exact += diff * diff;
    }
    const double coded = double(L2(r, int(i), int((i + 1) % n))) * step * step;
    off += std::abs(std::sqrt(coded) - std::sqrt(exact)) > 0.05 * std::sqrt(exact);
  }
  EXPECT_LE(off, 2 * n / kClippedRowShare);

  std::vector<int32_t> distinct;
  for (size_t i = 0; i < n; i++) {
    if (i % 10 == 0) {
      distinct.push_back(int32_t(i));
    } else {
      std::fill_n(&x[i * d], d, 0.f);
    }
  }
  Rows8 folded;
  ASSERT_TRUE(EncodeRows(*k_, x.data(), n, d, distinct, 4, &folded));
  std::vector<float> centered(x);
  for (size_t i = 0; i < n * d; i++) centered[i] -= folded.center[i % d];
  const auto [mn, mx] = RangeOfRows(centered, d, distinct);
  EXPECT_NEAR(std::sqrt(folded.inv_scale2), 1.1f * (mx - mn) / (k_->bits == 8 ? 255 : 126), 1e-6);
}

// The center row comes from fixed chunks of rows: the same center, and so the same codes, for any
// thread count.
TEST_P(PipnnInt8RowsTest, EncodeGivesTheSameCodesWhateverTheThreadCount) {
  const size_t n = 10000, d = 33;
  const std::vector<float> x = UnevenRows(n, d, &rng_);
  Rows8 one, many;
  ASSERT_TRUE(EncodeRows(*k_, x.data(), n, d, {}, 1, &one));
  ASSERT_TRUE(EncodeRows(*k_, x.data(), n, d, {}, 7, &many));
  for (size_t j = 0; j < d; j++) {
    ASSERT_EQ(one.center[j], MedianOfChunkMeans(x, n, d, j)) << "dim " << j;
    ASSERT_EQ(many.center[j], one.center[j]) << "dim " << j;
  }
  EXPECT_EQ(many.inv_scale2, one.inv_scale2);
  ASSERT_EQ(many.stride, one.stride);
  EXPECT_TRUE(std::equal(one.codes.get(), one.codes.get() + n * one.stride, many.codes.get()));
  EXPECT_TRUE(std::equal(one.norm.get(), one.norm.get() + n, many.norm.get()));
  EXPECT_TRUE(std::equal(one.sum.get(), one.sum.get() + n, many.sum.get()));
}

TEST_P(PipnnInt8RowsTest, EncodeClipsOutliersToTheirOwnEndAndRejectsNonFiniteRows) {
  const int top = k_->bits == 8 ? 127 : 63, bottom = k_->bits == 8 ? -128 : -63;
  const size_t n = 2000, d = 40;
  std::vector<float> x = UnevenRows(n, d, &rng_);
  // Far beyond what an int32 holds after scaling.
  x[5 * d + 3] = 3e30f;
  x[6 * d + 39] = -3e30f;
  x[7 * d] = std::numeric_limits<float>::max();
  Rows8 r = Encode(x, d);
  EXPECT_EQ(r.row(5)[3], top);
  EXPECT_EQ(r.row(6)[39], bottom);
  EXPECT_EQ(r.row(7)[0], top);

  for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()}) {
    for (size_t at : {size_t(0), size_t(17 * d + 16), n * d - 1}) {
      std::vector<float> y = x;
      y[at] = bad;
      Rows8 out;
      EXPECT_FALSE(EncodeRows(*k_, y.data(), n, d, {}, 4, &out)) << bad << " at " << at;
    }
  }
}

// By inner product the distance of two rows is -2 * scale^2 times their product, but for a
// constant, though the codes are of the rows less their center: off by no more than rounding the
// codes makes it. The rows have an offset in common, which the products are mostly made of.
TEST_P(PipnnInt8RowsTest, InnerProductDistancesFollowTheProductsOfTheRows) {
  for (size_t d : {1, 3, 64, 100, 960}) {
    for (float offset : {0.f, 2.f}) {
      const size_t n = 700;
      std::normal_distribution<float> g(offset, 1.f);
      std::vector<float> x(n * d);
      for (auto& v : x) v = std::min(std::max(g(rng_), offset - 2), offset + 2);
      const Rows8 r = EncodeForInnerProduct(x, d);
      EXPECT_NE(r.pair_terms(), r.norm.get());
      const double scale2 = double(r.scale) * r.scale;
      double constant = 0;
      for (size_t j = 0; j < d; j++) constant += std::pow(double(r.center[j]) + r.mid, 2);
      for (int a = 0; a < int(n); a += 23) {
        for (int b = 0; b < int(n); b += 17) {
          double dot = 0, codes = 0;
          for (size_t j = 0; j < d; j++) {
            dot += double(x[a * d + j]) * x[b * d + j];
            codes += std::abs(r.row(a)[j]) + std::abs(r.row(b)[j]);
          }
          // Each code is off by half a step at most, and each term by half.
          const double bound = codes + 0.5 * d + 1 + 1e-3 * scale2 * std::abs(dot);
          ASSERT_NEAR(double(PairDistance(r, a, b)), 2 * scale2 * (constant - dot), bound)
              << "d=" << d << " offset " << offset << " rows " << a << ", " << b;
        }
      }
    }
  }
}

// Rows far from the origin and close together: their products, in code steps, are beyond 32 bits.
TEST_P(PipnnInt8RowsTest, InnerProductsOutOfRangeAreRefused) {
  const size_t n = 500, d = 64;
  std::normal_distribution<float> g(0.f, 1.f);
  std::vector<float> x(n * d);
  for (float offset : {10.f, 1e5f}) {
    for (auto& v : x) v = offset + g(rng_);
    Rows8 r = Encode(x, d);
    EXPECT_EQ(UseInnerProduct(x.data(), 4, &r), offset == 10.f) << offset;
  }
}

// By L2 and by inner product.
TEST_P(PipnnInt8RowsTest, BlockKnnMatchesPlainLoops) {
  for (size_t d : {1, 3, 4, 63, 64, 65, 96, 100, 128, 256, 960, 1536}) {
    for (bool inner_product : {false, true}) {
      const size_t n = 1500;
      const std::vector<float> x = UnevenRows(n, d, &rng_);
      const Rows8 r = inner_product ? EncodeForInnerProduct(x, d) : Encode(x, d);
      for (size_t s : {1, 2, 7, 15, 16, 17, 47, 48, 49, 55, 96, 100, 567, 1024}) {
        for (int k : {1, 2, 4, 6, 64, 255}) {
          if (k > 6 && s > 100 && d > 128) continue;  // enough of the large k
          std::vector<int32_t> ids(n);
          for (size_t i = 0; i < n; i++) ids[i] = int32_t(i);
          std::shuffle(ids.begin(), ids.end(), rng_);
          ids.resize(s);
          std::sort(ids.begin(), ids.end());
          std::vector<int32_t> I(s * k), D(s * k);
          k_->block_knn(r, ids.data(), s, k, &sc_, I.data(), D.data());
          for (size_t i = 0; i < s; i += s > 200 ? 13 : 1) {
            std::vector<int64_t> all;
            for (size_t j = 0; j < s; j++) {
              if (j != i) all.push_back(PairDistance(r, ids[i], ids[j]));
            }
            std::sort(all.begin(), all.end());
            std::set<int32_t> seen;
            for (int t = 0; t < k; t++) {
              const int32_t nb = I[i * k + t];
              if (size_t(t) >= all.size()) {
                ASSERT_EQ(nb, -1) << "d=" << d << " s=" << s << " k=" << k;
                continue;
              }
              ASSERT_TRUE(nb >= 0 && size_t(nb) < s && size_t(nb) != i)
                  << "d=" << d << " s=" << s << " k=" << k;
              ASSERT_TRUE(seen.insert(nb).second) << "a neighbor listed twice";
              ASSERT_EQ(D[i * k + t], all[t])
                  << "d=" << d << " s=" << s << " k=" << k << " row " << i << " rank " << t;
              ASSERT_EQ(PairDistance(r, ids[i], ids[nb]), all[t])
                  << "d=" << d << " s=" << s << " k=" << k;
            }
          }
        }
      }
    }
  }
}

TEST_P(PipnnInt8RowsTest, AssignCentersMatchesPlainLoops) {
  for (size_t d : {1, 3, 4, 63, 64, 65, 100, 256, 960, 1536}) {
    const size_t n = 1500;
    const Rows8 r = Encode(UnevenRows(n, d, &rng_), d);
    for (size_t L : {1, 5, 16, 17, 48, 49, 100, 1000}) {
      for (int f : {1, 3, 5, 16, 33}) {
        if (size_t(f) > L) continue;
        std::vector<int32_t> centers(n), ids(333);
        for (size_t i = 0; i < n; i++) centers[i] = int32_t(i);
        for (size_t i = 0; i < ids.size(); i++) ids[i] = int32_t(i * 4 + 1);
        std::shuffle(centers.begin(), centers.end(), rng_);
        centers.resize(L);
        Centers8 packed;
        k_->pack_centers(r, centers.data(), L, &packed);
        std::vector<uint16_t> out(ids.size() * f);
        k_->assign_centers(r, ids.data(), ids.size(), packed, f, &sc_, out.data());
        for (size_t i = 0; i < ids.size(); i += 7) {
          std::vector<int64_t> all;
          for (int32_t q : centers) all.push_back(L2(r, ids[i], q));
          std::vector<int64_t> sorted = all;
          std::sort(sorted.begin(), sorted.end());
          std::set<uint16_t> seen;
          for (int t = 0; t < f; t++) {
            const uint16_t c = out[i * f + t];
            ASSERT_LT(c, L);
            ASSERT_TRUE(seen.insert(c).second) << "a center listed twice";
            ASSERT_EQ(all[c], sorted[t])
                << "d=" << d << " L=" << L << " f=" << f << " row " << i << " rank " << t;
          }
        }
      }
    }
  }
}

TEST_P(PipnnInt8RowsTest, PruneMatchesPlainLoops) {
  for (size_t d : {1, 3, 4, 63, 64, 65, 96, 100, 128, 256, 960, 1536}) {
    for (bool inner_product : {false, true}) {
      const size_t n = 1500;
      const std::vector<float> x = UnevenRows(n, d, &rng_);
      const Rows8 r = inner_product ? EncodeForInnerProduct(x, d) : Encode(x, d);
      for (size_t l : {0, 1, 3, 4, 5, 30, 128, 255}) {
        for (int R : {1, 16, 64, 300}) {
          std::vector<int32_t> c(n);
          for (size_t i = 0; i < n; i++) c[i] = int32_t(i);
          std::shuffle(c.begin(), c.end(), rng_);
          const int32_t q = c.back();
          c.resize(l);
          std::vector<int32_t> out(R, 12345);
          k_->prune(r, q, c.data(), l, R, &sc_, out.data());
          std::vector<int32_t> distances(l + 1, 12345);
          k_->distances(r, q, c.data(), l, &sc_, distances.data());
          for (size_t t = 0; t < l; t++) {
            ASSERT_EQ(distances[t], PairDistance(r, q, c[t])) << "d=" << d << " t=" << t;
          }
          ASSERT_EQ(distances[l], 12345) << "wrote past the last distance";
          std::vector<std::pair<int64_t, int32_t>> by_distance;
          for (int32_t v : c) by_distance.push_back({PairDistance(r, q, v), v});
          std::sort(by_distance.begin(), by_distance.end());
          std::vector<int32_t> want;
          for (const auto& p : by_distance) {
            if (int(want.size()) == R) break;
            bool keep = true;
            for (int32_t y : want) {
              if (float(PairDistance(r, p.second, y)) < float(p.first)) keep = false;
            }
            if (keep) want.push_back(p.second);
          }
          want.resize(R, -1);
          ASSERT_EQ(want, out) << "d=" << d << " l=" << l << " R=" << R;
        }
      }
    }
  }
}

// Codes at the ends of the range, where the dot products are largest: nothing may saturate or
// overflow.
TEST_P(PipnnInt8RowsTest, DistancesAreExactAtTheEndsOfTheCodeRange) {
  const int top = k_->bits == 8 ? 127 : 63, bottom = k_->bits == 8 ? -128 : -63;
  for (size_t d : {64, 1000, 4096, 32768}) {  // 32768: kMaxDim
    // Rows of all-top, all-bottom, alternating, half-and-half and mixed codes.
    const size_t n = 96;
    std::vector<float> x(n * d);
    for (size_t i = 0; i < n; i++) {
      for (size_t j = 0; j < d; j++) {
        const int pattern = i % 6;
        x[i * d + j] = pattern == 0   ? 9.f
                       : pattern == 1 ? -9.f
                       : pattern == 2 ? (j % 2 ? 9.f : -9.f)
                       : pattern == 3 ? (j < d / 2 ? 9.f : -9.f)
                       : pattern == 4 ? (j % 3 ? -9.f : 9.f)
                                      : (float((i * 31 + j * 17) % 19) - 9.f) / 8;
      }
    }
    // Encoded with a fixed range of [-1.28, 1.27], which the 9s are far outside.
    Rows8 r;
    r.n = n;
    r.d = d;
    r.stride = k_->stride(d);
    r.codes.reset(new int8_t[n * r.stride]);
    r.norm.reset(new int32_t[n]);
    r.sum.reset(new int32_t[n]);
    const std::vector<float> center(d, 0.f);
    for (size_t i = 0; i < n; i++) {
      ASSERT_TRUE(k_->encode_row(x.data() + i * d, center.data(), d, r.stride, 0.f, 100.f,
                                 r.codes.get() + i * r.stride, r.norm.get() + i, r.sum.get() + i));
    }
    ASSERT_EQ(r.row(0)[0], top);
    ASSERT_EQ(r.row(1)[d - 1], bottom);
    ASSERT_EQ(r.sum[0], top * int(d));
    ASSERT_EQ(r.norm[1], bottom * bottom * int(d));

    std::vector<int32_t> ids(n);
    for (size_t i = 0; i < n; i++) ids[i] = int32_t(i);
    const int k = 8;
    std::vector<int32_t> I(n * k), D(n * k);
    k_->block_knn(r, ids.data(), n, k, &sc_, I.data(), D.data());
    for (size_t i = 0; i < n; i++) {
      std::vector<int64_t> all;
      for (size_t j = 0; j < n; j++) {
        if (j != i) all.push_back(L2(r, i, j));
      }
      std::sort(all.begin(), all.end());
      for (int t = 0; t < k; t++)
        ASSERT_EQ(D[i * k + t], all[t]) << "d=" << d << " row " << i << " rank " << t;
    }

    Centers8 packed;
    k_->pack_centers(r, ids.data(), n, &packed);
    const int f = 5;
    std::vector<uint16_t> out(n * f);
    k_->assign_centers(r, ids.data(), n, packed, f, &sc_, out.data());
    for (size_t i = 0; i < n; i++) {
      std::vector<int64_t> all;
      for (size_t j = 0; j < n; j++) all.push_back(L2(r, i, j));
      std::vector<int64_t> sorted = all;
      std::sort(sorted.begin(), sorted.end());
      for (int t = 0; t < f; t++)
        ASSERT_EQ(all[out[i * f + t]], sorted[t]) << "d=" << d << " row " << i;
    }

    for (int32_t q : {0, 1, 2, 3, 4, 5, 50}) {
      std::vector<int32_t> c;
      for (size_t i = 0; i < n; i++) {
        if (int32_t(i) != q) c.push_back(int32_t(i));
      }
      std::vector<int32_t> got(n);
      k_->prune(r, q, c.data(), c.size(), int(n), &sc_, got.data());
      std::vector<int32_t> distances(c.size());
      k_->distances(r, q, c.data(), c.size(), &sc_, distances.data());
      for (size_t t = 0; t < c.size(); t++) ASSERT_EQ(distances[t], L2(r, q, c[t])) << "d=" << d;
      std::vector<std::pair<int64_t, int32_t>> by_distance;
      for (int32_t v : c) by_distance.push_back({L2(r, q, v), v});
      std::sort(by_distance.begin(), by_distance.end());
      std::vector<int32_t> want;
      for (const auto& p : by_distance) {
        bool keep = true;
        for (int32_t y : want) {
          if (float(L2(r, p.second, y)) < float(p.first)) keep = false;
        }
        if (keep) want.push_back(p.second);
      }
      want.resize(n, -1);
      ASSERT_EQ(want, got) << "d=" << d << " q=" << q;
    }
  }
}

// The pool's rules on a map: the best candidate per bucket, and the `capacity` best of those.
struct ReferencePool {
  int capacity;
  std::map<uint16_t, std::pair<uint16_t, int32_t>> by_bucket;

  void Offer(int32_t id, uint16_t bucket, uint16_t key) {
    const std::pair<uint16_t, int32_t> c{key, id};
    auto it = by_bucket.find(bucket);
    if (it != by_bucket.end()) {
      it->second = std::min(it->second, c);
    } else if (int(by_bucket.size()) < capacity) {
      by_bucket[bucket] = c;
    } else {
      auto worst =
          std::max_element(by_bucket.begin(), by_bucket.end(),
                           [](const auto& a, const auto& b) { return a.second < b.second; });
      if (c < worst->second) {
        by_bucket.erase(worst);
        by_bucket[bucket] = c;
      }
    }
  }

  void ExpectEquals(const Pool8& p, const std::string& what) const {
    ASSERT_EQ(*p.count, by_bucket.size()) << what;
    for (int t = 0; t < *p.count; t++) {
      auto it = by_bucket.find(p.bucket[t]);
      ASSERT_TRUE(it != by_bucket.end()) << what;
      ASSERT_EQ(it->second.first, p.key[t]) << what;
      ASSERT_EQ(it->second.second, p.id[t]) << what;
    }
  }
};

TEST_P(PipnnInt8RowsTest, PoolKeepsTheBestPerBucket) {
  for (int capacity : {1, 15, 16, 17, 31, 32, 33, 64, 96, 128, 255}) {
    for (int rep = 0; rep < 20; rep++) {
      PoolTable table(1, capacity, nullptr, 1);
      const Pool8 pool = table.pool(0);
      // Few keys, so ties are common and the id has to break them.
      std::vector<uint16_t> buckets(2000), keys(2000);
      for (int i = 0; i < 2000; i++) {
        buckets[i] = uint16_t(rng_() % 4096);
        keys[i] = uint16_t(rng_() % (rep % 2 ? 500 : 7));
      }
      ReferencePool want{capacity, {}};
      for (int n = 0; n < 6000; n++) {
        const int i = int(rng_() % 2000);
        k_->offer(pool, i, buckets[i], keys[i]);
        want.Offer(i, buckets[i], keys[i]);
      }
      want.ExpectEquals(pool, "capacity " + std::to_string(capacity));
    }
  }
}

// A block's links offered to the pools of both ends, with buckets from the sketches; rows 0, 3, 6,
// ... repeat the row before them and share its pool.
TEST_P(PipnnInt8RowsTest, OfferBlockMatchesPlainLoops) {
  const size_t n = 3000, d = 48;
  const Rows8 r = Encode(UnevenRows(n, d, &rng_), d);
  std::vector<float> sketch(n * 16);
  std::normal_distribution<float> nd;
  for (auto& v : sketch)
    v = std::round(nd(rng_) * 2) / 2;  // equal components are common: >= must be exact
  for (unsigned bits : {12u, 16u, 3u}) {
    for (int capacity : {5, 48, 109, 255}) {
      for (bool shared : {false, true}) {
        const unsigned mask = (1u << bits) - 1;
        std::vector<int32_t> slot_of(n);
        size_t pools = 0;
        for (size_t i = 0; i < n; i++)
          slot_of[i] = shared && i % 3 == 0 && i > 0 ? slot_of[i - 1] : int32_t(pools++);
        PoolTable table(pools, capacity, shared ? slot_of.data() : nullptr, 2);
        std::vector<ReferencePool> want(pools, ReferencePool{capacity, {}});
        for (size_t s : {1, 2, 9, 300, 1024}) {
          for (int k : {1, 4, 40}) {
            std::vector<int32_t> ids(n);
            for (size_t i = 0; i < n; i++) ids[i] = int32_t(i);
            std::shuffle(ids.begin(), ids.end(), rng_);
            ids.resize(s);
            std::sort(ids.begin(), ids.end());
            std::vector<int32_t> I(s * k), D(s * k);
            k_->block_knn(r, ids.data(), s, k, &sc_, I.data(), D.data());
            std::vector<uint16_t> key(s * k);
            for (size_t t = 0; t < s * k; t++) key[t] = uint16_t(D[t] % 977);
            // Inner product gives a link a key of its own at either end, L2 the same key twice.
            std::vector<uint16_t> rev_key(key);
            if (k == 4) {
              for (size_t t = 0; t < s * k; t++) rev_key[t] = uint16_t(D[t] % 1009);
            }
            k_->offer_block(ids.data(), s, k, I.data(), key.data(), rev_key.data(), sketch.data(),
                            mask, table, &sc_);

            auto bucket = [&](int32_t row, int32_t cand) {
              unsigned h = 0;
              for (unsigned b = 0; b < 16; b++)
                h |= unsigned(sketch[cand * 16 + b] - sketch[row * 16 + b] >= 0) << b;
              return uint16_t(h & mask);
            };
            for (size_t i = 0; i < s; i++) {
              for (int t = 0; t < k && I[i * k + t] >= 0; t++) {
                const int32_t a = ids[i], b = ids[I[i * k + t]];
                want[table.slot(a)].Offer(b, bucket(a, b), key[i * k + t]);
                want[table.slot(b)].Offer(a, bucket(b, a), rev_key[i * k + t]);
              }
            }
          }
        }
        for (size_t p = 0; p < pools; p++) {
          want[p].ExpectEquals(table.pool(p), "bits " + std::to_string(bits) + " capacity " +
                                                  std::to_string(capacity) + " pool " +
                                                  std::to_string(p));
          if (::testing::Test::HasFatalFailure()) return;
        }
        for (size_t i = 0; i < n; i++)
          ASSERT_EQ(table.LockOf(int32_t(i))->load(), 0) << "a pool left locked";
      }
    }
  }
}

// The sketch in the summation order the buckets depend on: four accumulators per component, fused
// multiply-adds.
TEST_P(PipnnInt8RowsTest, SketchMatchesPlainLoops) {
  std::normal_distribution<float> nd;
  for (size_t d : {1, 2, 3, 4, 5, 7, 100, 256, 961}) {
    std::vector<float> x(d), planes(d * 16), out(16);
    for (auto& v : x) v = nd(rng_);
    for (auto& v : planes) v = nd(rng_);
    k_->sketch_row(x.data(), d, planes.data(), out.data());
    for (int i = 0; i < 16; i++) {
      float acc[4] = {0, 0, 0, 0};
      size_t j = 0;
      for (; j + 4 <= d; j += 4) {
        for (int u = 0; u < 4; u++) acc[u] = std::fma(x[j + u], planes[(j + u) * 16 + i], acc[u]);
      }
      for (; j < d; j++) acc[0] = std::fma(x[j], planes[j * 16 + i], acc[0]);
      ASSERT_EQ(out[i], (acc[0] + acc[1]) + (acc[2] + acc[3])) << "d=" << d << " component " << i;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Levels, PipnnInt8RowsTest, ::testing::Values("avx512vnni", "avx2"));

TEST(PipnnInt8KernelsTest, BestKernelsFollowTheCpuUnlessForced) {
  const Int8Kernels* best = BestKernels();
  if (KernelsFor("avx512vnni") != nullptr) {
    EXPECT_EQ(best, KernelsFor("avx512vnni"));
    EXPECT_EQ(best->bits, 8);
  } else {
    EXPECT_EQ(best, KernelsFor("avx2"));
  }
  EXPECT_EQ(KernelsFor("scalar"), nullptr);
  if (KernelsFor("avx2") != nullptr) {
    ForceKernelLevelForTest("avx2");
    EXPECT_EQ(BestKernels(), KernelsFor("avx2"));
    EXPECT_EQ(BestKernels()->bits, 7);
  }
  ForceKernelLevelForTest("none");
  EXPECT_EQ(BestKernels(), nullptr);
  ForceKernelLevelForTest(nullptr);
  EXPECT_EQ(BestKernels(), best);
}

}  // namespace
}  // namespace pipnn
}  // namespace tenann
