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

#include "tenann/index/internal/rabitq_util.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "faiss/IndexHNSW.h"
#include "faiss/IndexRaBitQ.h"
#include "faiss/VectorTransform.h"
#include "faiss/impl/RaBitQuantizer.h"
#include "faiss/utils/distances.h"
#include "tenann/common/logging.h"
#include "tenann/index/parameters.h"

namespace tenann {
namespace rabitq {

std::unique_ptr<faiss::BlockHadamardRotation> MakeRotation(int dim, int nbits) {
  T_CHECK_GT(dim, 0);
  const int multiple = nbits > 1 ? 64 : dim <= 128 ? 128 : 256;
  const int padded = (dim + multiple - 1) / multiple * multiple;
  return std::make_unique<faiss::BlockHadamardRotation>(dim, padded, kRotationSeed);
}

float InnerProductQueryScale(size_t dim, const float* query, const float* center) {
  // Below this cosine the center is about as far from the query at any length.
  constexpr double kMinCosine = 0.1;
  double qq = 0, cc = 0, qc = 0;
  for (size_t j = 0; j < dim; j++) {
    const double q = query[j], c = center[j];
    qq += q * q;
    cc += c * c;
    qc += q * c;
  }
  const double cosine = qc / std::sqrt(qq * cc);
  const auto scale = static_cast<float>(std::sqrt(cc / qq) / std::max(cosine, kMinCosine));
  // A query or center that is zero or not finite leaves the query as it is.
  return std::isfinite(cosine) && std::isnormal(scale) ? scale : 1.0f;
}

void CheckQuantizer(const faiss::RaBitQuantizer& quantizer, size_t dim, faiss::MetricType metric) {
  T_CHECK_EQ(quantizer.d, dim) << "the RaBitQ codes are of another dimension than the index";
  T_CHECK_EQ(quantizer.metric_type, metric) << "the RaBitQ codes are for another metric";
  T_CHECK(quantizer.nb_bits >= 1 && quantizer.nb_bits <= kMaxRaBitQBits)
      << "invalid RaBitQ bits " << static_cast<int>(quantizer.nb_bits);
  T_CHECK_EQ(quantizer.code_size, quantizer.compute_code_size(dim, quantizer.nb_bits))
      << "the RaBitQ codes are not of the size they need";
}

const float* CheckedCenter(const faiss::IndexHNSW& hnsw) {
  const auto* rabitq = dynamic_cast<const faiss::IndexRaBitQ*>(hnsw.storage);
  if (rabitq == nullptr) return nullptr;
  CheckQuantizer(rabitq->rabitq, hnsw.d, hnsw.metric_type);
  T_CHECK_EQ(rabitq->d, hnsw.d);
  T_CHECK_EQ(rabitq->ntotal, hnsw.ntotal);
  T_CHECK_EQ(rabitq->code_size, rabitq->rabitq.code_size);
  T_CHECK_EQ(rabitq->codes.size(), rabitq->ntotal * rabitq->code_size)
      << "the RaBitQ codes are not those of the rows";
  if (rabitq->ntotal == 0) return nullptr;
  T_CHECK_EQ(rabitq->center.size(), static_cast<size_t>(rabitq->d))
      << "the center of the RaBitQ codes is of another dimension";
  return rabitq->center.data();
}

bool IsFiniteRow(const float* row, size_t dim) {
  return std::isfinite(faiss::fvec_norm_L2sqr(row, dim));
}

double LongRowLimit(size_t n, size_t dim, const float* x) {
  std::vector<float> squares;
  squares.reserve(n);
  for (size_t i = 0; i < n; i++) {
    const float squared = faiss::fvec_norm_L2sqr(x + i * dim, dim);
    if (std::isfinite(squared) && squared > 0) squares.push_back(squared);
  }
  if (squares.empty()) return std::numeric_limits<double>::infinity();
  const auto nth = squares.begin() + (squares.size() - 1) * 9 / 10;
  std::nth_element(squares.begin(), nth, squares.end());
  return 4 * std::sqrt(static_cast<double>(*nth));
}

size_t FiniteMean(size_t n, size_t dim, const float* x, std::vector<float>* mean) {
  const double limit = LongRowLimit(n, dim, x);
  std::vector<double> sum(dim, 0.0);
  size_t count = 0;
  for (size_t i = 0; i < n; i++) {
    const float* row = x + i * dim;
    const float squared = faiss::fvec_norm_L2sqr(row, dim);
    if (!std::isfinite(squared)) continue;
    const double length = std::sqrt(static_cast<double>(squared));
    const double weight = length > limit ? limit / length : 1.0;
    for (size_t j = 0; j < dim; j++) sum[j] += weight * row[j];
    count++;
  }
  mean->assign(dim, 0.0f);
  if (count > 0) {
    for (size_t j = 0; j < dim; j++) (*mean)[j] = static_cast<float>(sum[j] / count);
  }
  return count;
}

void ForEachRotatedBatch(const faiss::BlockHadamardRotation& rotation, size_t n, const float* x,
                         const std::function<void(size_t, size_t, const float*)>& fn) {
  if (n == 0) return;
  const size_t d = rotation.d_in;
  const size_t p = rotation.d_out;
  std::vector<float> rotated(std::min(n, kEncodeBatchRows) * p);
  for (size_t first = 0; first < n; first += kEncodeBatchRows) {
    const size_t rows = std::min(kEncodeBatchRows, n - first);
    rotation.apply_noalloc(rows, x + first * d, rotated.data());
    fn(first, rows, rotated.data());
  }
}

}  // namespace rabitq
}  // namespace tenann
