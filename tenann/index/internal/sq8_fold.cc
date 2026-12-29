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

#include "tenann/index/internal/sq8_fold.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <memory>
#include <typeinfo>
#include <utility>
#include <vector>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexIDMap.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/IndexScalarQuantizer.h"
#include "faiss/impl/DistanceComputer.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/sq_fold_kernels.h"

namespace tenann {
namespace {

using faiss::idx_t;

// Dimension weights s_j^2 alike enough for one int16 scale: the widest no more than 16x the median. Where one range
// is far wider than the median (an outlier dimension), the narrow ones would round to a few steps.
bool WeightsAlike(const std::vector<float>& s) {
  if (s.empty()) return false;
  std::vector<float> w(s.size());
  for (size_t j = 0; j < s.size(); ++j) w[j] = s[j] * s[j];
  const float wmax = *std::max_element(w.begin(), w.end());
  std::nth_element(w.begin(), w.begin() + w.size() / 2, w.end());
  const float wmed = w[w.size() / 2];
  return wmed > 0 && wmax <= 16.0f * wmed;
}

// Ranges far from any embedding would overflow the folded multipliers and their int16 scale (1e30 rows), or, with
// every range tiny (1e-20 rows), take them below the smallest normal float: the scale becomes 0, and the multipliers
// divided by it anything. faiss keeps those.
bool RangesFoldable(const faiss::IndexScalarQuantizer& sq) {
  const std::vector<float>& trained = sq.sq.trained;  // vmin of every dimension, then vdiff
  for (float v : trained) {
    if (!std::isfinite(v) || std::fabs(v) > 1e12f) return false;
  }
  return *std::max_element(trained.begin() + trained.size() / 2, trained.end()) >= 1e-12f;
}

struct FoldedSq8Computer final : faiss::FlatCodesDistanceComputer {
  const faiss::IndexScalarQuantizer& ix;
  const size_t d;
  const float* sc;   // s_j = vdiff_j / 255
  const float* off;  // o_j = vmin_j + 0.5 s_j: code c decodes to o_j + s_j c
  const FoldKernels& kernels;
  const bool l2;
  // Inner product with dimension weights alike: the int16 kernels. L2 keeps the float kernels, which sum
  // (z_j - s_j c_j)^2 directly: an int16 L2 would subtract terms far larger than the distance they leave.
  const bool use_int16;
  std::vector<float> qf;    // inner product: q_j s_j; L2: z_j = q_j - o_j
  std::vector<int16_t> qa;  // int16 kernels: qf over alpha
  float alpha = 1;
  float bias = 0;  // inner product: sum_j q_j o_j

  FoldedSq8Computer(const faiss::IndexScalarQuantizer& ix, const float* sc, const float* off,
                    const FoldKernels& kernels, bool int16_ok)
      : faiss::FlatCodesDistanceComputer(ix.codes.data(), ix.code_size),
        ix(ix),
        d(ix.d),
        sc(sc),
        off(off),
        kernels(kernels),
        l2(ix.metric_type == faiss::METRIC_L2),
        use_int16(int16_ok && ix.metric_type == faiss::METRIC_INNER_PRODUCT),
        qf(ix.d),
        qa(use_int16 ? ix.d : 0) {}

  void set_query(const float* x) override {
    double b = 0;
    for (size_t j = 0; j < d; ++j) {
      if (l2) {
        qf[j] = x[j] - off[j];
      } else {
        qf[j] = x[j] * sc[j];
        b += static_cast<double>(x[j]) * off[j];
      }
    }
    bias = static_cast<float>(b);
    if (!use_int16) return;
    // Scale to int16 so that no int32 lane can overflow: a lane sums d/16 pairs of 255 * |a| at most.
    const double lane_pairs = static_cast<double>((d + 15) / 16);
    const double amax = std::min(32767.0, std::floor(2147483647.0 / (2.0 * 255.0 * lane_pairs)));
    float m = 0;
    for (size_t j = 0; j < d; ++j) m = std::max(m, std::fabs(qf[j]));
    alpha = m > 0 ? static_cast<float>(m / amax) : 1.0f;
    for (size_t j = 0; j < d; ++j) qa[j] = static_cast<int16_t>(std::lrint(qf[j] / alpha));
  }

  float distance_to_code(const uint8_t* code) override {
    if (l2) return kernels.l2(code, qf.data(), sc, d);
    if (use_int16) return bias + alpha * kernels.dot_i16(code, qa.data(), d);
    return bias + kernels.dot(code, qf.data(), d);
  }

  void distances_batch_4(const idx_t i0, const idx_t i1, const idx_t i2, const idx_t i3, float& d0, float& d1,
                         float& d2, float& d3) override {
    const uint8_t* c[4] = {codes + i0 * code_size, codes + i1 * code_size, codes + i2 * code_size,
                           codes + i3 * code_size};
    float o[4];
    if (l2) {
      kernels.l2_x4(c, qf.data(), sc, d, o);
      d0 = o[0], d1 = o[1], d2 = o[2], d3 = o[3];
      return;
    }
    if (use_int16) {
      kernels.dot_i16_x4(c, qa.data(), d, o);
      d0 = bias + alpha * o[0], d1 = bias + alpha * o[1], d2 = bias + alpha * o[2], d3 = bias + alpha * o[3];
      return;
    }
    kernels.dot_x4(c, qf.data(), d, o);
    d0 = bias + o[0], d1 = bias + o[1], d2 = bias + o[2], d3 = bias + o[3];
  }

  // Between two stored vectors, which graph construction asks for: decoded in registers.
  float symmetric_dis(idx_t i, idx_t j) override {
    const uint8_t* a = codes + i * code_size;
    const uint8_t* b = codes + j * code_size;
    return l2 ? kernels.l2_sym(a, b, sc, d) : kernels.ip_sym(a, b, sc, off, d);
  }
};

struct FoldedSq8Storage final : faiss::IndexScalarQuantizer {
  const FoldKernels& kernels;
  bool int16_ok = false;      // dimension weights alike: inner product takes the int16 kernels
  std::vector<float> scale;   // vdiff_j / 255
  std::vector<float> offset;  // vmin_j + 0.5 vdiff_j / 255
  FoldedSq8Storage(const faiss::IndexScalarQuantizer& o, const FoldKernels& kernels)
      : faiss::IndexScalarQuantizer(o), kernels(kernels), scale(o.d), offset(o.d) {
    for (size_t j = 0; j < scale.size(); ++j) {
      scale[j] = sq.trained[d + j] / 255.0f;
      offset[j] = sq.trained[j] + 0.5f * scale[j];
    }
    int16_ok = WeightsAlike(scale);
  }
  faiss::FlatCodesDistanceComputer* get_FlatCodesDistanceComputer() const override {
    return new FoldedSq8Computer(*this, scale.data(), offset.data(), kernels, int16_ok);
  }
};

// L2 norms of stored SQ4 codes. A build computes them as it adds rows; a read index starts with every norm unset
// (NaN) and a search computes one the first time it reaches its row, so loading pays nothing. Concurrent searches may
// compute the same norm: the same value, stored relaxed.
inline float LoadNorm(const float* p) {
  float v;
  __atomic_load(p, &v, __ATOMIC_RELAXED);
  return v;
}

inline void StoreNorm(float* p, float v) { __atomic_store(p, &v, __ATOMIC_RELAXED); }

// L2 subtracts as SQ8 does not: SQ4's step is 17 times SQ8's. Only a query nearly on the code grid is closer to a
// code than the rounding the subtraction leaves; its result may come out just below 0, which faiss never returns:
// kept at 0.
struct FoldedSq4Computer final : faiss::FlatCodesDistanceComputer {
  const faiss::IndexScalarQuantizer& ix;
  const size_t d, half;
  const float *se, *so, *oe, *oo;  // s_j = vdiff_j / 15, o_j = vmin_j + 0.5 s_j, even and odd dimensions
  float* norms;                    // L2: sum_j s_j^2 c_j^2 of every stored code, NaN until first computed
  const FoldKernels& kernels;
  const bool l2;
  std::vector<int16_t> ae, ao;  // q_j s_j (inner product) or z_j s_j (L2, z_j = q_j - o_j), over alpha
  std::vector<float> zq;        // the query, for codes from elsewhere
  float alpha = 1, bias = 0;    // inner product: sum_j q_j o_j; L2: sum_j z_j^2

  FoldedSq4Computer(const faiss::IndexScalarQuantizer& ix, const float* se, const float* so, const float* oe,
                    const float* oo, float* norms, const FoldKernels& kernels)
      : faiss::FlatCodesDistanceComputer(ix.codes.data(), ix.code_size),
        ix(ix),
        d(ix.d),
        half(ix.d / 2),
        se(se),
        so(so),
        oe(oe),
        oo(oo),
        norms(norms),
        kernels(kernels),
        l2(ix.metric_type == faiss::METRIC_L2),
        ae(ix.d / 2),
        ao(ix.d / 2),
        zq(ix.d) {}

  void set_query(const float* x) override {
    std::vector<float> a(d);
    double b = 0;
    float m = 0;
    for (size_t j = 0; j < d; ++j) {
      const float s = (j & 1) ? so[j / 2] : se[j / 2], o = (j & 1) ? oo[j / 2] : oe[j / 2];
      zq[j] = x[j];
      if (l2) {
        const float z = x[j] - o;
        a[j] = z * s;
        b += static_cast<double>(z) * z;
      } else {
        a[j] = x[j] * s;
        b += static_cast<double>(x[j]) * o;
      }
      m = std::max(m, std::fabs(a[j]));
    }
    bias = static_cast<float>(b);
    const double amax = std::min(32767.0, std::floor(2147483647.0 / (4.0 * 15.0 * static_cast<double>((d + 31) / 32))));
    alpha = m > 0 ? static_cast<float>(m / amax) : 1.0f;
    for (size_t k = 0; k < half; ++k) {
      ae[k] = static_cast<int16_t>(std::lrint(a[2 * k] / alpha));
      ao[k] = static_cast<int16_t>(std::lrint(a[2 * k + 1] / alpha));
    }
  }

  float Finish(float dot, idx_t i) const {
    if (l2) {
      float n = LoadNorm(norms + i);
      if (std::isnan(n)) {
        n = kernels.norm_4bit(codes + i * code_size, se, so, half);
        StoreNorm(norms + i, n);
      }
      return std::max(0.0f, bias - 2.0f * alpha * dot + n);
    }
    return bias + alpha * dot;
  }

  float distance_to_code(const uint8_t* code) override {
    const idx_t i = (code - codes) / code_size;
    if (code < codes || i >= ix.ntotal) {  // a code from elsewhere: decode it
      double r = 0;
      for (size_t j = 0; j < d; ++j) {
        const int c = (code[j / 2] >> ((j & 1) << 2)) & 0x0F;
        const float s = (j & 1) ? so[j / 2] : se[j / 2], o = (j & 1) ? oo[j / 2] : oe[j / 2];
        const float v = o + s * c;
        r += l2 ? static_cast<double>(zq[j] - v) * (zq[j] - v) : static_cast<double>(zq[j]) * v;
      }
      return static_cast<float>(r);
    }
    return Finish(kernels.dot_4bit(code, ae.data(), ao.data(), half), i);
  }

  void distances_batch_4(const idx_t i0, const idx_t i1, const idx_t i2, const idx_t i3, float& d0, float& d1,
                         float& d2, float& d3) override {
    const uint8_t* c[4] = {codes + i0 * code_size, codes + i1 * code_size, codes + i2 * code_size,
                           codes + i3 * code_size};
    float o[4];
    kernels.dot_4bit_x4(c, ae.data(), ao.data(), half, o);
    d0 = Finish(o[0], i0), d1 = Finish(o[1], i1), d2 = Finish(o[2], i2), d3 = Finish(o[3], i3);
  }

  float symmetric_dis(idx_t i, idx_t j) override {
    return kernels.sym_4bit(codes + i * code_size, codes + j * code_size, se, so, oe, oo, half, l2);
  }
};

struct FoldedSq4Storage final : faiss::IndexScalarQuantizer {
  const FoldKernels& kernels;
  std::vector<float> se, so, oe, oo;
  mutable std::vector<float> norms;  // L2: sum_j s_j^2 c_j^2 per stored code; not written
  FoldedSq4Storage(const faiss::IndexScalarQuantizer& o, const FoldKernels& kernels)
      : faiss::IndexScalarQuantizer(o), kernels(kernels), se(o.d / 2), so(o.d / 2), oe(o.d / 2), oo(o.d / 2) {
    for (size_t j = 0; j < static_cast<size_t>(d); ++j) {
      const float s = sq.trained[d + j] / 15.0f, off = sq.trained[j] + 0.5f * s;
      ((j & 1) ? so : se)[j / 2] = s;
      ((j & 1) ? oo : oe)[j / 2] = off;
    }
  }
  // Rows added to the storage: their norms, in parallel. Norms follow rows appended or reset; remove_ids and
  // permute_entries, which tenann never calls on HNSW storage, would leave them stale.
  void UpdateNorms() {
    if (metric_type != faiss::METRIC_L2) return;
    const idx_t n0 = static_cast<idx_t>(norms.size());
    norms.resize(ntotal);
#pragma omp parallel for if (ntotal - n0 > 4096)
    for (idx_t i = n0; i < ntotal; ++i)
      norms[i] = kernels.norm_4bit(codes.data() + i * code_size, se.data(), so.data(), d / 2);
  }
  void LazyNorms() {
    if (metric_type == faiss::METRIC_L2) norms.assign(ntotal, std::numeric_limits<float>::quiet_NaN());
  }
  void add(idx_t n, const float* x) override {
    faiss::IndexScalarQuantizer::add(n, x);
    UpdateNorms();
  }
  void add_sa_codes(idx_t n, const uint8_t* x, const idx_t* xids) override {
    faiss::IndexScalarQuantizer::add_sa_codes(n, x, xids);
    UpdateNorms();
  }
  void reset() override {
    faiss::IndexScalarQuantizer::reset();
    norms.clear();
  }
  faiss::FlatCodesDistanceComputer* get_FlatCodesDistanceComputer() const override {
    // L2 before its norms exist: faiss' own computer.
    if (metric_type == faiss::METRIC_L2 && static_cast<idx_t>(norms.size()) != ntotal) {
      return faiss::IndexScalarQuantizer::get_FlatCodesDistanceComputer();
    }
    return new FoldedSq4Computer(*this, se.data(), so.data(), oe.data(), oo.data(),
                                 metric_type == faiss::METRIC_L2 ? norms.data() : nullptr, kernels);
  }
};

// SQ4 runs only the int16 kernels, so it folds only where the dimension weights are alike.
faiss::IndexScalarQuantizer* MakeFoldedSq4(faiss::IndexScalarQuantizer* sq, const FoldKernels& kernels) {
  if ((sq->metric_type != faiss::METRIC_INNER_PRODUCT && sq->metric_type != faiss::METRIC_L2) || !sq->is_trained ||
      sq->d % 32 != 0 || sq->sq.trained.size() != 2 * sq->d || !RangesFoldable(*sq)) {
    return nullptr;
  }
  std::vector<float> s(sq->d);
  for (size_t j = 0; j < s.size(); ++j) s[j] = sq->sq.trained[sq->d + j] / 15.0f;
  if (!WeightsAlike(s)) return nullptr;
  // Moved, not copied: the copy below sees empty codes, then takes them.
  decltype(sq->codes) codes;
  std::swap(codes, sq->codes);
  auto folded = std::make_unique<FoldedSq4Storage>(*sq, kernels);
  std::swap(folded->codes, codes);
  folded->LazyNorms();
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    T_LOG(INFO) << "tenann: HNSW over SQ4 codes compared with the query folded into the code ranges ("
                << kernels.name << ")";
  }
  return folded.release();
}

faiss::IndexHNSW* UnwrapHnsw(faiss::Index* index) {
  for (;;) {
    if (auto* m = dynamic_cast<faiss::IndexIDMap*>(index)) {
      index = m->index;
    } else if (auto* t = dynamic_cast<faiss::IndexPreTransform*>(index)) {
      index = t->index;
    } else {
      return dynamic_cast<faiss::IndexHNSW*>(index);
    }
  }
}

}  // namespace

size_t FoldedSqExtraBytes(const faiss::Index* storage) {
  if (const auto* s8 = dynamic_cast<const FoldedSq8Storage*>(storage)) {
    return (s8->scale.capacity() + s8->offset.capacity()) * sizeof(float);
  }
  if (const auto* s4 = dynamic_cast<const FoldedSq4Storage*>(storage)) {
    return (s4->se.capacity() + s4->so.capacity() + s4->oe.capacity() + s4->oo.capacity() + s4->norms.capacity()) *
           sizeof(float);
  }
  return 0;
}

faiss::IndexScalarQuantizer* MakeFoldedSq(faiss::IndexScalarQuantizer* sq) {
  if (sq == nullptr) return nullptr;
  // Exactly faiss' own class: a storage already folded, or any other subclass, is left alone.
  if (typeid(*sq) != typeid(faiss::IndexScalarQuantizer)) return nullptr;
  const bool four_bits = sq->sq.qtype == faiss::ScalarQuantizer::QT_4bit;
  const FoldKernels* picked = PickFoldKernels(four_bits ? 4 : 8, sq->d);
  if (picked == nullptr) return nullptr;
  const FoldKernels& kernels = *picked;
  if (four_bits) return MakeFoldedSq4(sq, kernels);
  if (sq->sq.qtype != faiss::ScalarQuantizer::QT_8bit ||
      (sq->metric_type != faiss::METRIC_INNER_PRODUCT && sq->metric_type != faiss::METRIC_L2) || !sq->is_trained ||
      sq->d % 16 != 0 || sq->sq.trained.size() != 2 * sq->d || !RangesFoldable(*sq)) {
    return nullptr;
  }
  // Moved, not copied: the copy below sees empty codes, then takes them.
  decltype(sq->codes) codes;
  std::swap(codes, sq->codes);
  auto folded = std::make_unique<FoldedSq8Storage>(*sq, kernels);
  std::swap(folded->codes, codes);
  static std::atomic<bool> logged{false};
  if (!logged.exchange(true)) {
    T_LOG(INFO) << "tenann: HNSW over SQ8 codes compared with the query folded into the code ranges ("
                << kernels.name << ")";
  }
  return folded.release();
}

void FoldSq8Storage(faiss::Index* index) {
  if (index == nullptr) return;
  faiss::IndexHNSW* hnsw = UnwrapHnsw(index);
  if (hnsw == nullptr || !hnsw->own_fields || hnsw->storage == nullptr) return;
  auto* sq = dynamic_cast<faiss::IndexScalarQuantizer*>(hnsw->storage);
  if (faiss::IndexScalarQuantizer* folded = MakeFoldedSq(sq)) {
    hnsw->storage = folded;
    delete sq;
  }
}

}  // namespace tenann

#if !defined(__x86_64__) && !defined(__aarch64__)
namespace tenann {

// No kernels here: faiss' own distance computers serve.
const FoldKernels* PickFoldKernels(int, size_t) { return nullptr; }

const FoldKernels* FoldKernelsOf(const char*) { return nullptr; }

}  // namespace tenann
#endif
