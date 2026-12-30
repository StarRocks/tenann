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

#include "tenann/index/internal/pipnn/int8_rows.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#include "tenann/index/internal/arm_dotprod.h"

namespace tenann {
namespace pipnn {

namespace {

// Set by ForceKernelLevelForTest: 0 = by CPU, 1 = the level below, 2 = none.
int g_forced = 0;
const Int8Kernels* g_forced_kernels = nullptr;

const Int8Kernels* DetectKernels() {
  for (const char* level : {"avx512vnni", "avx512bw", "avx2", "dotprod"}) {
    if (const Int8Kernels* k = KernelsFor(level)) return k;
  }
  return nullptr;
}

}  // namespace

const Int8Kernels* KernelsFor(const char* level) {
#if defined(__x86_64__)
  __builtin_cpu_init();
  const std::string name = level;
  // The sketch runs AVX2 and FMA code at every level.
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return nullptr;
  if (name == "avx2") return internal::Avx2Kernels();
  if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") ||
      !__builtin_cpu_supports("avx512vl") || !__builtin_cpu_supports("avx512dq")) {
    return nullptr;
  }
  if (name == "avx512bw") return internal::Avx512BwKernels();
  if (name == "avx512vnni" && __builtin_cpu_supports("avx512vnni")) {
    return internal::Avx512VnniKernels();
  }
#elif defined(__aarch64__)
  if (std::string(level) == "dotprod")
    return CpuHasDotprod() ? internal::DotprodKernels() : nullptr;
#endif
  (void)level;
  return nullptr;
}

const Int8Kernels* BestKernels() {
  if (g_forced != 0) return g_forced_kernels;
  static const Int8Kernels* const best = DetectKernels();
  return best;
}

void ForceKernelLevelForTest(const char* level) {
  if (level == nullptr) {
    g_forced = 0;
    g_forced_kernels = nullptr;
    return;
  }
  g_forced_kernels = KernelsFor(level);
  g_forced = std::string(level) == "none" ? 2 : 1;
}

PoolTable::PoolTable(size_t pools, int capacity, const int32_t* slot_of, int threads)
    : pools_(pools), capacity_(capacity), slot_of_(slot_of) {
  const size_t per_pool = size_t(capacity) * 8 + 2;
  chunks_.reserve((pools + kChunkPools - 1) / kChunkPools);
  for (size_t begin = 0; begin < pools; begin += kChunkPools) {
    chunks_.emplace_back(new uint8_t[std::min(kChunkPools, pools - begin) * per_pool]);
  }
  locks_.reset(new std::atomic<uint8_t>[pools]);
  // Touches every page now, in the threads that will fill them.
#pragma omp parallel for schedule(static, 8) num_threads(threads)
  for (int64_t i = 0; i < int64_t(pools); i++) {
    const Pool8 p = pool(size_t(i));
    memset(p.bucket, 0, size_t(capacity) * 8);
    *p.count = 0;
    *p.farthest = kNoFarthest;
    locks_[i].store(0, std::memory_order_relaxed);
  }
}

namespace {

// The mean of the rows. Chunks of a fixed number of rows are summed in double, and their sums in
// order: the same bits whatever the thread count.
std::unique_ptr<float[]> MeanRow(const float* x, size_t n, size_t d, int threads) {
  constexpr size_t kChunkRows = 256;
  const size_t chunks = (n + kChunkRows - 1) / kChunkRows;
  std::vector<double> sums(chunks * d, 0.0);
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t c = 0; c < int64_t(chunks); c++) {
    double* sum = sums.data() + size_t(c) * d;
    const size_t begin = size_t(c) * kChunkRows, end = std::min(n, begin + kChunkRows);
    for (size_t i = begin; i < end; i++) {
      for (size_t j = 0; j < d; j++) sum[j] += x[i * d + j];
    }
  }
  std::unique_ptr<float[]> mean(new float[d]);
  for (size_t j = 0; j < d; j++) {
    double sum = 0;
    for (size_t c = 0; c < chunks; c++) sum += sums[c * d + j];
    mean[j] = static_cast<float>(sum / double(n));
  }
  return mean;
}

// The smallest and the largest value of a row less |center|. In lanes, which the compiler turns
// into vector code. A NaN is passed over: the encoding ends at it.
void RowExtremes(const float* x, const float* center, size_t d, float* low, float* high) {
  constexpr size_t kLanes = 8;
  float lo[kLanes], hi[kLanes];
  std::fill(lo, lo + kLanes, std::numeric_limits<float>::infinity());
  std::fill(hi, hi + kLanes, -std::numeric_limits<float>::infinity());
  size_t j = 0;
  for (; j + kLanes <= d; j += kLanes) {
    for (size_t t = 0; t < kLanes; t++) {
      const float v = x[j + t] - center[j + t];
      lo[t] = v < lo[t] ? v : lo[t];
      hi[t] = v > hi[t] ? v : hi[t];
    }
  }
  for (; j < d; j++) {
    const float v = x[j] - center[j];
    lo[0] = v < lo[0] ? v : lo[0];
    hi[0] = v > hi[0] ? v : hi[0];
  }
  *low = *std::min_element(lo, lo + kLanes);
  *high = *std::max_element(hi, hi + kLanes);
}

// The least and the largest value of the rows less |center|. No row is left out, however far off: a
// clipped row seems close to rows it is far from, and draws the links of the whole graph. Where a
// few rows stretch the range until the others have only a few codes left, the build is given up
// (kMinPairSteps).
void CodeRange(const float* x, size_t n, size_t d, const float* center, int threads, float* lo,
               float* hi) {
  float mn = std::numeric_limits<float>::infinity(), mx = -std::numeric_limits<float>::infinity();
#pragma omp parallel for schedule(static) num_threads(threads) reduction(min : mn) \
    reduction(max : mx)
  for (int64_t i = 0; i < int64_t(n); i++) {
    float low, high;
    RowExtremes(x + size_t(i) * d, center, d, &low, &high);
    mn = std::min(mn, low);
    mx = std::max(mx, high);
  }
  *lo = mn;
  *hi = mx;
}

}  // namespace

bool EncodeRows(const Int8Kernels& kernels, const float* x, size_t n, size_t d, int threads,
                Rows8* out) {
  out->center = MeanRow(x, n, d, threads);
  const float* center = out->center.get();
  float mn, mx;
  CodeRange(x, n, d, center, threads, &mn, &mx);
  if (!(mx > mn)) return false;
  const float margin = 0.05f * std::max(mx - mn, 1e-20f);
  mn -= margin;
  mx += margin;
  if (!(std::isfinite(mn) && std::isfinite(mx) && mx > mn)) return false;
  // 8 bits: [mn, mx] onto -128..127; 7 bits: onto -63..63.
  const float scale = kernels.bits == 8 ? 255.f / (mx - mn) : 126.f / (mx - mn);
  const float mid = kernels.bits == 8 ? mn + 128.f / scale : (mn + mx) / 2;
  if (!(std::isfinite(scale) && scale > 0)) return false;

  out->n = n;
  out->d = d;
  out->stride = kernels.stride(d);
  out->mid = mid;
  out->scale = scale;
  // The pools only compare distances of one scale, so where the square of a very small or very
  // large step leaves a distance, up to 2^31 of them, outside the normal floats the integer
  // distances serve as they are.
  const float inv_scale2 = 1 / (scale * scale);
  out->inv_scale2 =
      std::isnormal(inv_scale2) && std::isfinite(inv_scale2 * 0x1p31f) ? inv_scale2 : 1;
  out->ip_term.reset();
  out->codes.reset(new int8_t[n * out->stride]);
  out->norm.reset(new int32_t[n]);
  out->sum.reset(new int32_t[n]);
  const size_t stride = out->stride;
  int8_t* codes = out->codes.get();
  int32_t *norm = out->norm.get(), *sum = out->sum.get();
  int bad = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(| : bad)
  for (int64_t i = 0; i < int64_t(n); i++) {
    bad |= !kernels.encode_row(x + i * d, center, d, stride, mid, scale, codes + i * stride,
                               norm + i, sum + i);
  }
  return bad == 0;
}

bool UseInnerProduct(const float* x, int threads, Rows8* rows) {
  // With o = center + mid, the row the codes are taken from, and codes a', b' = (a - o) * scale:
  //   -2 a.b + 2 o.o = |a - b|^2 - (|a - o|^2 + 2 o.(a - o)) - (|b - o|^2 + 2 o.(b - o))
  // Only |a - b|^2 is taken from the codes: (norm(a) + norm(b) - 2 a'.b') / scale^2. Its rounding
  // error shrinks with a - b, so close rows keep their order. The error of a'.b' by itself grows
  // with the lengths of a' and b', however close the rows are.
  // Twice a code product is under 2^30 and two terms are at most 2^29.
  constexpr double kMaxTerm = 1 << 28;
  const size_t d = rows->d;
  const std::unique_ptr<double[]> origin(new double[d]);
  for (size_t j = 0; j < d; j++) origin[j] = double(rows->center[j]) + rows->mid;
  const double scale2 = double(rows->scale) * rows->scale;
  rows->ip_term.reset(new int32_t[rows->n]);
  int32_t* terms = rows->ip_term.get();
  int too_large = 0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(| : too_large)
  for (int64_t i = 0; i < int64_t(rows->n); i++) {
    const float* row = x + size_t(i) * d;
    double part = 0;  // |a - o|^2 + 2 o.(a - o)
#pragma omp simd reduction(+ : part)
    for (size_t j = 0; j < d; j++) {
      const double from_origin = row[j] - origin[j];
      part += from_origin * (from_origin + 2 * origin[j]);
    }
    const double term = std::nearbyint(rows->norm[i] - part * scale2);
    const bool fits = std::abs(term) <= kMaxTerm;
    terms[i] = fits ? int32_t(term) : 0;
    too_large |= !fits;
  }
  return too_large == 0;
}

Rows8 SelectRows(const Rows8& rows, const std::vector<int32_t>& ids, int threads) {
  Rows8 out;
  out.n = ids.size();
  out.d = rows.d;
  out.stride = rows.stride;
  out.mid = rows.mid;
  out.scale = rows.scale;
  out.inv_scale2 = rows.inv_scale2;
  out.codes.reset(new int8_t[out.n * out.stride]);
  out.norm.reset(new int32_t[out.n]);
  out.sum.reset(new int32_t[out.n]);
  if (rows.ip_term != nullptr) out.ip_term.reset(new int32_t[out.n]);
#pragma omp parallel for schedule(static) num_threads(threads)
  for (int64_t i = 0; i < int64_t(ids.size()); i++) {
    const size_t from = size_t(ids[i]);
    memcpy(out.codes.get() + size_t(i) * out.stride, rows.row(from), out.stride);
    out.norm[i] = rows.norm[from];
    out.sum[i] = rows.sum[from];
    if (rows.ip_term != nullptr) out.ip_term[i] = rows.ip_term[from];
  }
  return out;
}

}  // namespace pipnn
}  // namespace tenann
