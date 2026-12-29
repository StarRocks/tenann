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

/*
 * The algorithm, its constants, the revival of centroids and the closing handover are derived from
 * faiss (faiss/Emeans.cpp and the e-means helpers of faiss/utils/distances.cpp), under its license:
 *
 * MIT License
 *
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include "tenann/index/internal/emeans.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <tuple>

#include "faiss/utils/distances.h"
#include "faiss/utils/random.h"

extern "C" {
// BLAS matrix product, with the 32-bit integers faiss calls it with.
int sgemm_(const char* transa, const char* transb, int* m, int* n, int* k, const float* alpha,
           const float* a, int* lda, const float* b, int* ldb, const float* beta, float* c,
           int* ldc);
}

namespace tenann {

namespace {

// Constants of faiss's e-means. The batch and step laws are those of faiss 1.16.1, which our recall
// and list sizes were measured with; faiss main has refitted them since (#6047).
constexpr double kMinStepFactor = 0.1;  // the step ends at this share of its first value
constexpr size_t kRevivalInterval = 5;  // updates between two revivals
constexpr float kInitialMass = 1.0f / 65536;
constexpr double kRemovalThreshold = 0.3;  // of the median removal cost: below it, may move
constexpr double kSplitGain = 2.0 / M_PI;  // gain of a split, per unit of the donor's axis norm
constexpr size_t kQualityLawMaxDim = 16;
// (C, a, b, c) of batch = C k^a n^b epochs^c: above 16 dimensions, and up to 16.
constexpr double kThroughputLaw[4] = {0.035134, 0.134749, 0.876473, 0.813344};
constexpr double kQualityLaw[4] = {0.00439175, 0.134749, 0.876473, 0.813344};
// (C, a, b, c, e) of step = C k^a batch^b n^c epochs^e.
constexpr double kStepLaw[5] = {0.8244, -0.4617, 0.9003, -0.4498, -0.1057};
// A batch's sums and counts are float32, which counts rows exactly up to here.
constexpr size_t kMaxBatchRows = size_t(1) << 24;

// Rows and centroids of one BLAS product. BLAS may round a product by its shape, so the shapes are
// fixed: the distances of a row are then the same on any number of threads.
constexpr size_t kBlockRows = 512;
constexpr size_t kCentroidTile = 1024;
// Loops over fewer floats than this stay on one thread.
constexpr size_t kMinParallelSize = 65536;

constexpr float kInfinity = std::numeric_limits<float>::infinity();
constexpr const char* kNotFinite = "a row holds a value that is not finite, or too large";

struct Recipe {
  size_t batch_size = 0;
  double first_step = 0;
  size_t total_steps = 0;
};

// The nearest power of two in log scale, at least 1.
size_t RoundPowerOfTwo(double value) {
  if (value <= 1) return 1;
  size_t low = 1;
  while (2 * low <= static_cast<size_t>(value)) low *= 2;
  return value * value < 2.0 * low * low ? low : 2 * low;
}

// Rows the run trains on: all of them, or the sample of max_points_per_centroid per centroid.
size_t NumTrainingRows(size_t k, size_t n, const EmeansOptions& options) {
  const size_t limit = static_cast<size_t>(std::max(options.max_points_per_centroid, 0)) * k;
  return limit == 0 ? n : std::min(n, limit);
}

// Batch size and first step of the fitted laws, for n training rows.
Recipe MakeRecipe(size_t d, size_t k, size_t n, int epochs) {
  const double kd = k, nd = n, passes = epochs;
  const bool quality = d <= kQualityLawMaxDim;
  const double* b = quality ? kQualityLaw : kThroughputLaw;
  const double raw = b[0] * std::pow(kd, b[1]) * std::pow(nd, b[2]) * std::pow(passes, b[3]);
  // The two laws were fitted with different caps.
  const size_t cap = quality ? n / 2 : RoundPowerOfTwo(nd / 2);
  Recipe recipe;
  recipe.batch_size = std::max<size_t>(1, std::min(RoundPowerOfTwo(std::min(raw, nd)), cap));
  const double* s = kStepLaw;
  const double step = s[0] * std::pow(kd, s[1]) * std::pow(recipe.batch_size, s[2]) *
                      std::pow(nd, s[3]) * std::pow(passes, s[4]);
  recipe.first_step = std::min(std::max(step, 1e-4), 1.0);
  recipe.total_steps = epochs * ((n + recipe.batch_size - 1) / recipe.batch_size);
  return recipe;
}

// Whether none of the values is NaN or infinite: no float has all its exponent bits set.
bool AllFinite(const float* x, size_t count) {
  constexpr size_t kChunk = 1 << 16;
  constexpr uint32_t kExponent = 0x7f800000u;
  const int64_t chunks = (count + kChunk - 1) / kChunk;
  bool finite = true;
#pragma omp parallel for reduction(&& : finite)
  for (int64_t c = 0; c < chunks; c++) {
    const size_t begin = c * kChunk, end = std::min(count, begin + kChunk);
    uint32_t bad = 0;
    for (size_t i = begin; i < end; i++) {
      uint32_t bits;
      std::memcpy(&bits, x + i, sizeof(bits));
      bad |= (bits & kExponent) == kExponent;
    }
    finite = finite && bad == 0;
  }
  return finite;
}

// Why e-means cannot run on such an input; empty when it can. Like faiss k-means, it takes no row
// with a value that is not finite, whether sampled or not.
std::string WhyNotRunnable(size_t d, size_t k, size_t n, const float* x,
                           const EmeansOptions& options) {
  if (options.epochs <= 0) return "the number of epochs is not positive";
  if (d == 0 || k == 0) return "no dimension or no centroid";
  if (n < k * static_cast<size_t>(std::max(options.min_points_per_centroid, 1))) {
    return "fewer than " + std::to_string(options.min_points_per_centroid) + " rows per centroid";
  }
  if (n > static_cast<size_t>(std::numeric_limits<int>::max())) return "more than 2^31 - 1 rows";
  const Recipe recipe = MakeRecipe(d, k, NumTrainingRows(k, n, options), options.epochs);
  if (recipe.batch_size > kMaxBatchRows) return "a batch of more than 2^24 rows";
  if (!AllFinite(x, n * d)) return kNotFinite;
  return "";
}

// |x|, summed in double: the squares of a finite float can overflow.
double Norm(size_t d, const float* x) {
  double sum = 0;
  for (size_t t = 0; t < d; t++) sum += static_cast<double>(x[t]) * x[t];
  return std::sqrt(sum);
}

// Scales each of the n rows of x to unit length; zero rows stay zero.
void NormalizeRows(size_t d, size_t n, float* x) {
#pragma omp parallel for if (n * d > kMinParallelSize)
  for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
    float* row = x + i * d;
    const double norm = Norm(d, row);
    if (norm > 0) {
      for (size_t t = 0; t < d; t++) row[t] = row[t] / norm;
    }
  }
}

// Squared distance: float differences, squared and summed in double.
double SquaredDistance(size_t d, const float* a, const float* b) {
  double sum = 0;
  for (size_t t = 0; t < d; t++) {
    const double diff = a[t] - b[t];
    sum += diff * diff;
  }
  return sum;
}

// products[r * nc + j] = <row r, centroid j>, for nr rows and nc centroids.
void InnerProducts(size_t d, const float* centroids, size_t nc, const float* rows, size_t nr,
                   float* products) {
  int nci = nc, nri = nr, di = d;
  const float one = 1, zero = 0;
  sgemm_("Transpose", "Not transpose", &nci, &nri, &di, &one, centroids, &di, rows, &di, &zero,
         products, &nci);
}

// One run of e-means. Next to faiss::Emeans it keeps only what IVF training uses: whole passes over
// rows held in memory, cost-based revival and the closing handover.
class Emeans {
 public:
  Emeans(size_t d, size_t k, size_t n, const float* x, const EmeansOptions& options);

  // False when the distances of a row to the centroids are not finite: its values are too large.
  bool Train(std::vector<float>* centroids);
  EmeansStats stats() const { return {pass_objective_, num_splits_, split_events_.size()}; }
  const std::vector<int32_t>& labels() const { return labels_; }

 private:
  // Buffers of one thread: the rows of a block, their inner products with a tile of centroids,
  // their squared norms, and a row's offset from its centroid.
  struct Workspace {
    std::vector<float> rows, products, norms, offset;
  };
  // A split of the last pass: `child` moved next to `donor` once `rows_before` rows were assigned.
  struct SplitEvent {
    int64_t donor, rows_before, child;
    bool operator<(const SplitEvent& o) const {
      return std::tie(donor, rows_before, child) < std::tie(o.donor, o.rows_before, o.child);
    }
  };
  struct Splits {
    std::vector<int32_t> donors;   // split in two
    std::vector<int32_t> targets;  // moved next to their donor
  };

  void SampleRows(size_t n);
  void AllocateBuffers();
  void InitCentroids();

  bool RunPass(int epoch);
  void StartPass(int epoch);
  bool AssignBatch(const int* rows, size_t m);
  void AssignBlock(const int* rows, size_t begin, size_t end, const float* centroids, Workspace* w);
  void AccumulateBatch(const int* rows, size_t m);
  void KeepLabels(size_t rows_before, size_t m);
  void UpdateCentroids(size_t rows_assigned);
  void ApplyBatch(double step);
  void UpdateAxis(size_t j, float step);
  Splits ChooseSplits() const;
  void ApplySplits(const Splits& splits, size_t rows_assigned);

  bool HandOverLastPass();
  bool HandOverRows(std::vector<bool>* stale);
  void ReassignSplitRows(const std::vector<bool>& stale, std::vector<bool>* rebuild);
  void RebuildLastPassSums(const std::vector<bool>& rebuild);
  std::vector<float> FinalCentroids() const;

  const float* Row(size_t i) const { return x_ + (sample_.empty() ? i : sample_[i]) * d_; }
  // The centroids rows are assigned to: unit directions if spherical.
  const float* AssignmentCentroids() const {
    return options_.spherical ? unit_positions_.data() : positions_.data();
  }

  const size_t d_, k_;
  const float* const x_;
  const EmeansOptions options_;
  size_t n_ = 0;             // training rows
  std::vector<int> sample_;  // their row numbers in x_, sorted; empty when every row is used
  Recipe recipe_;

  // The model: centroids and masses as exponential averages over the batches.
  std::vector<float> positions_;       // k * d
  std::vector<float> unit_positions_;  // spherical: the centroids at unit length
  std::vector<float> mass_;            // k
  std::vector<float> centroid_norms_;  // squared norms of the centroids; zeros if spherical
  size_t step_ = 0;

  // Revival: per centroid, the averages [U | R] of its long-axis sums (d) and of its removal cost,
  // the sums of the current batch, and the unit long axes.
  std::vector<float> removal_stats_;  // k * (d + 1)
  std::vector<float> batch_removal_;  // k * (d + 1)
  std::vector<float> axes_;           // k * d
  size_t num_splits_ = 0;

  // The current batch: per row (in visiting order) its two nearest centroids, per centroid the
  // sum (d) and count of its rows.
  std::vector<float> nearest_, second_;
  std::vector<int32_t> batch_labels_, batch_second_labels_;
  std::vector<float> batch_stats_;  // k * (d + 1)

  // The current pass. The sums and labels are kept in the last one, for the final centroids.
  std::vector<int> order_;              // the rows in visiting order
  std::vector<double> pass_counts_;     // k
  std::vector<double> pass_sums_;       // k * d
  std::vector<int32_t> labels_;         // by row
  std::vector<int32_t> second_labels_;  // by visiting order
  std::vector<int64_t> moved_at_;       // rows assigned when a centroid last moved, -1 if never
  std::vector<SplitEvent> split_events_;
  double pass_objective_ = 0;
  bool last_pass_ = false;

  std::vector<Workspace> workspaces_;  // one per thread
};

Emeans::Emeans(size_t d, size_t k, size_t n, const float* x, const EmeansOptions& options)
    : d_(d), k_(k), x_(x), options_(options) {
  SampleRows(n);
  recipe_ = MakeRecipe(d_, k_, n_, options_.epochs);
  AllocateBuffers();
}

bool Emeans::Train(std::vector<float>* centroids) {
  InitCentroids();
  for (int epoch = 0; epoch < options_.epochs; epoch++) {
    if (!RunPass(epoch)) return false;
  }
  if (!HandOverLastPass()) return false;
  *centroids = FinalCentroids();
  return true;
}

// Above max_points_per_centroid rows per centroid, picks that many at random: the first entries of
// faiss's rand_perm(n, seed), in row order.
void Emeans::SampleRows(size_t n) {
  n_ = NumTrainingRows(k_, n, options_);
  if (n_ == n) return;
  sample_.resize(n);
  std::iota(sample_.begin(), sample_.end(), 0);
  faiss::RandomGenerator rng(options_.seed);
  for (size_t i = 0; i < n_; i++) {
    std::swap(sample_[i], sample_[i + rng.rand_int(static_cast<int>(n - i))]);
  }
  sample_.resize(n_);
  sample_.shrink_to_fit();
  std::sort(sample_.begin(), sample_.end());
}

// The work buffers of every batch and pass, allocated once; the last pass adds its sums and labels.
void Emeans::AllocateBuffers() {
  const size_t batch = recipe_.batch_size;
  mass_.assign(k_, kInitialMass);
  centroid_norms_.assign(k_, 0);
  removal_stats_.assign(k_ * (d_ + 1), 0);
  batch_removal_.assign(k_ * (d_ + 1), 0);
  batch_stats_.assign(k_ * (d_ + 1), 0);
  nearest_.resize(batch);
  second_.resize(batch);
  batch_labels_.resize(batch);
  batch_second_labels_.resize(batch);
  order_.resize(n_);
  pass_counts_.resize(k_);
  workspaces_.resize(omp_in_parallel() ? 1 : omp_get_max_threads());
  for (auto& w : workspaces_) {
    w.rows.resize(kBlockRows * d_);
    w.products.resize(kBlockRows * std::min(k_, kCentroidTile));
    w.norms.resize(kBlockRows);
    w.offset.resize(d_);
  }
}

// Starts from k random rows, with random unit axes.
void Emeans::InitCentroids() {
  faiss::rand_perm(order_.data(), n_, options_.seed);
  positions_.resize(k_ * d_);
  for (size_t j = 0; j < k_; j++) std::copy_n(Row(order_[j]), d_, &positions_[j * d_]);
  if (options_.spherical) {
    NormalizeRows(d_, k_, positions_.data());
    unit_positions_ = positions_;
  }
  axes_.resize(k_ * d_);
  faiss::float_randn(axes_.data(), k_ * d_, options_.seed);
  faiss::fvec_renorm_L2(d_, k_, axes_.data());
}

// One pass over the rows in a new random order, a batch at a time.
bool Emeans::RunPass(int epoch) {
  StartPass(epoch);
  for (size_t done = 0; done < n_; done += recipe_.batch_size) {
    const int* rows = order_.data() + done;
    const size_t m = std::min(recipe_.batch_size, n_ - done);
    if (!AssignBatch(rows, m)) return false;
    pass_objective_ +=
        std::accumulate(nearest_.data(), nearest_.data() + m, options_.spherical ? 2.0 * m : 0.0);
    AccumulateBatch(rows, m);
    if (last_pass_) KeepLabels(done, m);
    UpdateCentroids(done + m);
  }
  return true;
}

void Emeans::StartPass(int epoch) {
  last_pass_ = epoch + 1 == options_.epochs;
  faiss::rand_perm(order_.data(), n_, options_.seed + 1 + epoch);
  std::fill(pass_counts_.begin(), pass_counts_.end(), 0.0);
  pass_objective_ = 0;
  if (last_pass_) {
    pass_sums_.assign(k_ * d_, 0);
    labels_.assign(n_, -1);
    second_labels_.assign(n_, -1);
    moved_at_.assign(k_, -1);
  }
}

// Finds the two nearest centroids of each of the m rows, block by block over the threads. False
// when a row has none: its distances are not finite.
bool Emeans::AssignBatch(const int* rows, size_t m) {
  const float* centroids = AssignmentCentroids();
  if (!options_.spherical) faiss::fvec_norms_L2sqr(centroid_norms_.data(), centroids, d_, k_);
  const int64_t blocks = (m + kBlockRows - 1) / kBlockRows;
#pragma omp parallel for schedule(dynamic) if (blocks > 1) \
    num_threads(static_cast<int>(workspaces_.size()))
  for (int64_t b = 0; b < blocks; b++) {
    const size_t begin = b * kBlockRows;
    AssignBlock(rows, begin, std::min(m, begin + kBlockRows), centroids,
                &workspaces_[omp_get_thread_num()]);
  }
  const int32_t* labels = batch_labels_.data();
  return std::find(labels, labels + m, -1) == labels + m;
}

// The two nearest centroids of the rows [begin, end) of a batch: squared L2 distances, or -2 times
// the inner product if spherical. A tie keeps the lower centroid.
void Emeans::AssignBlock(const int* rows, size_t begin, size_t end, const float* centroids,
                         Workspace* w) {
  const size_t m = end - begin;
  for (size_t r = 0; r < m; r++) {
    std::copy_n(Row(rows[begin + r]), d_, &w->rows[r * d_]);
    w->norms[r] = faiss::fvec_norm_L2sqr(&w->rows[r * d_], d_);
  }
  std::fill_n(&nearest_[begin], m, kInfinity);
  std::fill_n(&second_[begin], m, kInfinity);
  std::fill_n(&batch_labels_[begin], m, -1);
  std::fill_n(&batch_second_labels_[begin], m, -1);
  // L2 distances below zero are rounding errors; inner products have no floor.
  const float floor = options_.spherical ? -kInfinity : 0;
  for (size_t j0 = 0; j0 < k_; j0 += kCentroidTile) {
    const size_t tile = std::min(kCentroidTile, k_ - j0);
    InnerProducts(d_, centroids + j0 * d_, tile, w->rows.data(), m, w->products.data());
    for (size_t r = 0; r < m; r++) {
      // A row whose norm is not finite gets no centroid.
      if (!std::isfinite(w->norms[r])) continue;
      const float* product = &w->products[r * tile];
      const float* centroid_norm = &centroid_norms_[j0];
      const float row_norm = options_.spherical ? 0 : w->norms[r];
      float d1 = nearest_[begin + r], d2 = second_[begin + r];
      int32_t l1 = batch_labels_[begin + r], l2 = batch_second_labels_[begin + r];
      for (size_t j = 0; j < tile; j++) {
        float distance = row_norm + centroid_norm[j] - 2 * product[j];
        if (distance < floor) distance = floor;
        if (distance < d2) {
          if (distance < d1) {
            d2 = d1, l2 = l1;
            d1 = distance, l1 = static_cast<int32_t>(j0 + j);
          } else {
            d2 = distance, l2 = static_cast<int32_t>(j0 + j);
          }
        }
      }
      nearest_[begin + r] = d1, second_[begin + r] = d2;
      batch_labels_[begin + r] = l1, batch_second_labels_[begin + r] = l2;
    }
  }
}

// Adds each row to the sum and count of its centroid, and to its revival sums (p y for the offset
// y and p = <y, axis>; d2 - d1). A thread owns a range of centroids: same sums on any thread count.
void Emeans::AccumulateBatch(const int* rows, size_t m) {
  std::fill(batch_stats_.begin(), batch_stats_.end(), 0.0f);
  // The offset is from the centroid the row was assigned to, the unit one if spherical, as in
  // faiss 1.16.1; faiss main takes it from the averaged position (#6009).
  const float* centroids = AssignmentCentroids();
#pragma omp parallel if (m * d_ > kMinParallelSize) \
    num_threads(static_cast<int>(workspaces_.size()))
  {
    const int64_t threads = omp_get_num_threads(), rank = omp_get_thread_num();
    const int64_t first = k_ * rank / threads, last = k_ * (rank + 1) / threads;
    float* y = workspaces_[rank].offset.data();
    for (size_t r = 0; r < m; r++) {
      const int64_t j = batch_labels_[r];
      if (j < first || j >= last) continue;
      const float* row = Row(rows[r]);
      float* sum = &batch_stats_[j * (d_ + 1)];
      faiss::fvec_add(d_, sum, row, sum);
      sum[d_] += 1;
      faiss::fvec_sub(d_, row, centroids + j * d_, y);
      const float p = faiss::fvec_inner_product(y, &axes_[j * d_], d_);
      float* removal = &batch_removal_[j * (d_ + 1)];
      faiss::fvec_madd(d_, removal, p, y, removal);
      const float cost = second_[r] - nearest_[r];
      removal[d_] += std::isfinite(cost) ? cost : 0;
    }
  }
}

// Last pass: the labels by row, the second-nearest labels by visiting order.
void Emeans::KeepLabels(size_t rows_before, size_t m) {
  for (size_t r = 0; r < m; r++) {
    labels_[order_[rows_before + r]] = batch_labels_[r];
    second_labels_[rows_before + r] = batch_second_labels_[r];
  }
}

// Applies the batch with the step of the cosine schedule, then every few updates moves centroids
// that are cheap to remove next to those worth splitting.
void Emeans::UpdateCentroids(size_t rows_assigned) {
  const double progress = static_cast<double>(step_) / recipe_.total_steps;
  const double cosine = 0.5 * (1.0 + std::cos(M_PI * progress));
  ApplyBatch(recipe_.first_step * (kMinStepFactor + (1.0 - kMinStepFactor) * cosine));
  if ((step_ + 1) % kRevivalInterval == 0) ApplySplits(ChooseSplits(), rows_assigned);
  if (options_.spherical) {
    unit_positions_ = positions_;
    NormalizeRows(d_, k_, unit_positions_.data());
  }
  step_++;
}

// Moves every centroid, its mass and its revival averages towards the batch by `step`
// (N = (1 - step) N + step n, c += (step n / N) (batch mean - c)), and adds the batch to the pass.
void Emeans::ApplyBatch(double step) {
  const float alpha = step, decay = 1.0 - step;
  // At step 1 a centroid with rows becomes their mean, and one without keeps its mass.
  const bool replace = step == 1;
#pragma omp parallel for if (k_ * d_ > kMinParallelSize)
  for (int64_t j = 0; j < static_cast<int64_t>(k_); j++) {
    const float* batch = &batch_stats_[j * (d_ + 1)];
    const float count = batch[d_];
    float* removal = &removal_stats_[j * (d_ + 1)];
    for (size_t t = 0; t <= d_; t++) removal[t] *= decay;
    removal[d_] += alpha * batch_removal_[j * (d_ + 1) + d_];
    if (count != 0) UpdateAxis(j, alpha);

    pass_counts_[j] += count;
    if (last_pass_) {
      for (size_t t = 0; t < d_; t++) pass_sums_[j * d_ + t] += batch[t];
    }
    if (!replace) mass_[j] *= decay;
    if (count <= 0) continue;
    const float added = alpha * count;
    const float mass = (replace ? 0.0f : mass_[j]) + added;
    const float weight = added / mass;
    float* c = &positions_[j * d_];
    for (size_t t = 0; t < d_; t++) {
      const float mean = batch[t] / count;
      c[t] = weight == 1 ? mean : c[t] + weight * (mean - c[t]);
    }
    mass_[j] = mass;
  }
}

// Oja update of a centroid's long axis: U += step * (the batch's sums of p y), axis = U / |U|.
void Emeans::UpdateAxis(size_t j, float step) {
  float* u = &removal_stats_[j * (d_ + 1)];
  float* batch = &batch_removal_[j * (d_ + 1)];
  faiss::fvec_madd(d_, u, step, batch, u);
  const double norm = Norm(d_, u);
  if (norm > 0) {
    for (size_t t = 0; t < d_; t++) axes_[j * d_ + t] = u[t] / norm;
  }
  std::fill_n(batch, d_ + 1, 0.0f);
}

// Pairs the centroids cheapest to remove (cost zero, or under 0.3 of the median) with the donors
// of longest axis, as long as a pair's split gains more than its removal costs.
Emeans::Splits Emeans::ChooseSplits() const {
  std::vector<double> removal(k_);
  std::vector<float> axis_norm(k_);
  for (size_t j = 0; j < k_; j++) {
    const float* stats = &removal_stats_[j * (d_ + 1)];
    removal[j] = stats[d_];
    axis_norm[j] = Norm(d_, stats);
  }
  std::vector<double> sorted = removal;
  std::sort(sorted.begin(), sorted.end());
  const double median = k_ % 2 ? sorted[k_ / 2] : (sorted[k_ / 2 - 1] + sorted[k_ / 2]) / 2;
  std::vector<int32_t> candidates, donors;
  for (size_t j = 0; j < k_; j++) {
    if (removal[j] <= 0 || removal[j] < kRemovalThreshold * median) {
      candidates.push_back(j);
    } else if (mass_[j] > 0) {
      donors.push_back(j);
    }
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [&](int32_t a, int32_t b) { return removal[a] < removal[b]; });
  std::stable_sort(donors.begin(), donors.end(),
                   [&](int32_t a, int32_t b) { return axis_norm[a] > axis_norm[b]; });
  Splits splits;
  for (size_t i = 0; i < std::min(candidates.size(), donors.size()); i++) {
    const double cost = removal[candidates[i]];
    if (cost > 0 && kSplitGain * axis_norm[donors[i]] <= cost) break;
    splits.donors.push_back(donors[i]);
    splits.targets.push_back(candidates[i]);
  }
  return splits;
}

// Moves each target onto its donor and puts the pair at c -/+ s u along the donor's axis u, with
// s = sqrt(2 |U| / (pi N)): the half-means of a Gaussian. Both get half of the donor's statistics.
void Emeans::ApplySplits(const Splits& splits, size_t rows_assigned) {
  for (size_t i = 0; i < splits.donors.size(); i++) {
    const size_t donor = splits.donors[i], target = splits.targets[i];
    float* stats = &removal_stats_[donor * (d_ + 1)];
    const double norm = Norm(d_, stats);
    const double spread = std::isfinite(norm) ? std::sqrt(2.0 * (norm / mass_[donor]) / M_PI) : 0;
    float* c = &positions_[donor * d_];
    float* child = &positions_[target * d_];
    const float* axis = &axes_[donor * d_];
    faiss::fvec_madd(d_, c, static_cast<float>(spread), axis, child);
    faiss::fvec_madd(d_, c, -static_cast<float>(spread), axis, c);
    if (std::equal(c, c + d_, child)) {
      // Coincident copies would tie on every row: nudge one coordinate.
      const float next = std::nextafter(child[0], kInfinity);
      child[0] = std::isfinite(next) ? next : std::nextafter(child[0], -kInfinity);
    }
    mass_[donor] = mass_[target] = mass_[donor] / 2;
    for (size_t t = 0; t <= d_; t++) stats[t] /= 2;
    std::copy_n(stats, d_ + 1, &removal_stats_[target * (d_ + 1)]);
    std::copy_n(axis, d_, &axes_[target * d_]);
    if (last_pass_) {
      moved_at_[target] = rows_assigned;
      split_events_.push_back({static_cast<int64_t>(donor), static_cast<int64_t>(rows_assigned),
                               static_cast<int64_t>(target)});
    }
  }
  num_splits_ += splits.donors.size();
}

// Gives the rows assigned to a centroid before a last-pass split moved it, or split it, to the
// centroid they belong to now: the final centroids are the means of their last-pass rows.
bool Emeans::HandOverLastPass() {
  if (split_events_.empty()) return true;
  std::vector<bool> stale, rebuild;
  if (!HandOverRows(&stale)) return false;
  ReassignSplitRows(stale, &rebuild);
  RebuildLastPassSums(rebuild);
  return true;
}

// A row assigned to a centroid that moved afterwards takes its second-nearest centroid, or, if
// that one moved after the row too, is assigned again. Marks these rows in *stale.
bool Emeans::HandOverRows(std::vector<bool>* stale) {
  stale->assign(n_, false);
  std::vector<int> search;
  for (size_t rank = 0; rank < n_; rank++) {
    const int i = order_[rank];
    if (static_cast<int64_t>(rank) >= moved_at_[labels_[i]]) continue;
    (*stale)[i] = true;
    const int32_t second = second_labels_[rank];
    if (second >= 0 && moved_at_[second] <= static_cast<int64_t>(rank)) {
      labels_[i] = second;
    } else {
      search.push_back(i);
    }
  }
  for (size_t begin = 0; begin < search.size(); begin += recipe_.batch_size) {
    const size_t m = std::min(recipe_.batch_size, search.size() - begin);
    if (!AssignBatch(search.data() + begin, m)) return false;
    for (size_t r = 0; r < m; r++) labels_[search[begin + r]] = batch_labels_[r];
  }
  return true;
}

// A row assigned to a donor before the donor's next split goes to the nearer of that split's two
// centroids, unless the moved one moved again. Marks the centroids whose rows changed in *rebuild.
void Emeans::ReassignSplitRows(const std::vector<bool>& stale, std::vector<bool>* rebuild) {
  std::sort(split_events_.begin(), split_events_.end());
  rebuild->assign(k_, false);
  for (const SplitEvent& split : split_events_) {
    (*rebuild)[split.donor] = (*rebuild)[split.child] = true;
  }
  const float* centroids = AssignmentCentroids();
  for (size_t rank = 0; rank < n_; rank++) {
    const int i = order_[rank];
    const int64_t own = labels_[i];
    if (stale[i]) {
      (*rebuild)[own] = true;
      continue;
    }
    // The first split of `own` after this row.
    const auto next = std::lower_bound(split_events_.begin(), split_events_.end(),
                                       SplitEvent{own, static_cast<int64_t>(rank) + 1, 0});
    if (next == split_events_.end() || next->donor != own ||
        moved_at_[next->child] != next->rows_before) {
      continue;
    }
    const double to_child = SquaredDistance(d_, Row(i), centroids + next->child * d_);
    const double to_own = SquaredDistance(d_, Row(i), centroids + own * d_);
    if (to_child < to_own || (to_child == to_own && next->child < own)) labels_[i] = next->child;
  }
}

// Sums again, from the labels, the last-pass rows of the centroids marked in `rebuild`.
void Emeans::RebuildLastPassSums(const std::vector<bool>& rebuild) {
  for (size_t j = 0; j < k_; j++) {
    if (!rebuild[j]) continue;
    std::fill_n(&pass_sums_[j * d_], d_, 0.0);
    pass_counts_[j] = 0;
  }
  for (size_t rank = 0; rank < n_; rank++) {
    const int i = order_[rank];
    const size_t j = labels_[i];
    if (!rebuild[j]) continue;
    const float* row = Row(i);
    double* sum = &pass_sums_[j * d_];
    for (size_t t = 0; t < d_; t++) sum[t] += row[t];
    pass_counts_[j] += 1;
  }
}

// Each centroid is the mean of its last-pass rows, or stays where it is without any; at unit
// length if spherical.
std::vector<float> Emeans::FinalCentroids() const {
  std::vector<float> centroids = positions_;
  for (size_t j = 0; j < k_; j++) {
    if (pass_counts_[j] <= 0) continue;
    const double* sum = &pass_sums_[j * d_];
    for (size_t t = 0; t < d_; t++) centroids[j * d_ + t] = sum[t] / pass_counts_[j];
  }
  if (options_.spherical && options_.unit_centroids) NormalizeRows(d_, k_, centroids.data());
  return centroids;
}

}  // namespace

bool TrainEmeans(size_t d, size_t k, size_t n, const float* x, const EmeansOptions& options,
                 std::vector<float>* centroids, std::string* reason, EmeansStats* stats,
                 std::vector<int32_t>* labels) {
  *reason = WhyNotRunnable(d, k, n, x, options);
  if (!reason->empty()) return false;
  Emeans emeans(d, k, n, x, options);
  if (!emeans.Train(centroids)) *reason = kNotFinite;
  if (stats != nullptr) *stats = emeans.stats();
  if (labels != nullptr) *labels = emeans.labels();
  return reason->empty();
}

}  // namespace tenann
