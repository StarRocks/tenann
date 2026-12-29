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
#include <cstring>

#include "faiss/IndexPreTransform.h"
#include "faiss/VectorTransform.h"
#include "faiss/impl/RaBitQuantizer.h"
#include "faiss/utils/distances.h"
#include "tenann/common/logging.h"

namespace tenann {
namespace rabitq {

namespace {

// The unnormalized Walsh-Hadamard butterfly, as faiss runs it.
void FwhtInPlace(float* buf, size_t n) {
  for (size_t step = 1; step < n; step *= 2) {
    for (size_t i = 0; i < n; i += step * 2) {
      for (size_t j = i; j < i + step; j++) {
        const float a = buf[j];
        const float b = buf[j + step];
        buf[j] = a + b;
        buf[j + step] = a - b;
      }
    }
  }
}

}  // namespace

std::unique_ptr<faiss::HadamardRotation> MakeRotation(int dim) {
  T_CHECK_GT(dim, 0);
  return std::make_unique<faiss::HadamardRotation>(dim, kRotationSeed);
}

void RotateOne(const faiss::HadamardRotation& rotation, const float* x, float* out) {
  T_CHECK(rotation.is_trained) << "the Hadamard rotation has no signs";
  const size_t d = rotation.d_in;
  const size_t p = rotation.d_out;
  T_CHECK_EQ(rotation.signs1.size(), p);
  T_CHECK_EQ(rotation.signs2.size(), p);
  T_CHECK_EQ(rotation.signs3.size(), p);
  // Each unnormalized transform scales the norm by sqrt(p); faiss scales once at the end.
  const float total_scale = 1.0f / (p * std::sqrt(static_cast<float>(p)));
  for (size_t j = 0; j < d; j++) out[j] = x[j] * rotation.signs1[j];
  for (size_t j = d; j < p; j++) out[j] = 0.0f;
  FwhtInPlace(out, p);
  for (size_t j = 0; j < p; j++) out[j] *= rotation.signs2[j];
  FwhtInPlace(out, p);
  for (size_t j = 0; j < p; j++) out[j] *= rotation.signs3[j];
  FwhtInPlace(out, p);
  for (size_t j = 0; j < p; j++) out[j] *= total_scale;
}

const float* ApplyChainToOne(const faiss::IndexPreTransform& transform, const float* x,
                             std::vector<float>* scratch) {
  const float* in = x;
  // Two halves of the scratch take turns as input and output.
  size_t width = 0;
  for (const auto* vt : transform.chain) {
    width = std::max<size_t>(width, std::max(vt->d_in, vt->d_out));
  }
  scratch->resize(2 * width);
  float* buffers[2] = {scratch->data(), scratch->data() + width};
  int next = 0;
  for (const auto* vt : transform.chain) {
    float* out = buffers[next];
    next ^= 1;
    if (const auto* hr = dynamic_cast<const faiss::HadamardRotation*>(vt)) {
      RotateOne(*hr, in, out);
    } else if (const auto* nt = dynamic_cast<const faiss::NormalizationTransform*>(vt);
               nt != nullptr && nt->norm == 2.0f) {
      // What NormalizationTransform::apply_noalloc does.
      std::memcpy(out, in, sizeof(float) * vt->d_in);
      faiss::fvec_renorm_L2(vt->d_in, 1, out);
    } else {
      vt->apply_noalloc(1, in, out);
    }
    in = out;
  }
  return in;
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
  T_CHECK(quantizer.nb_bits >= 1 && quantizer.nb_bits <= 9)
      << "invalid RaBitQ bits " << static_cast<int>(quantizer.nb_bits);
  T_CHECK_EQ(quantizer.code_size, quantizer.compute_code_size(dim, quantizer.nb_bits))
      << "the RaBitQ codes are not of the size they need";
}

bool IsFiniteRow(const float* row, size_t dim) {
  return std::isfinite(faiss::fvec_norm_L2sqr(row, dim));
}

size_t FiniteMean(size_t n, size_t dim, const float* x, std::vector<float>* mean) {
  std::vector<double> sum(dim, 0.0);
  size_t count = 0;
  for (size_t i = 0; i < n; i++) {
    const float* row = x + i * dim;
    if (!IsFiniteRow(row, dim)) continue;
    for (size_t j = 0; j < dim; j++) sum[j] += row[j];
    count++;
  }
  mean->assign(dim, 0.0f);
  if (count > 0) {
    for (size_t j = 0; j < dim; j++) (*mean)[j] = static_cast<float>(sum[j] / count);
  }
  return count;
}

void ForEachRotatedBatch(const faiss::HadamardRotation& rotation, size_t n, const float* x,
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
