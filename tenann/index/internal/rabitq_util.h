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

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "faiss/MetricType.h"

namespace faiss {
struct HadamardRotation;
struct IndexPreTransform;
struct RaBitQuantizer;
}  // namespace faiss

namespace tenann {
namespace rabitq {

/// Seed of the Hadamard rotation's random sign flips. The file keeps it, and a reader rebuilds the
/// signs from it.
constexpr uint32_t kRotationSeed = 12345;

/// Rows rotated and encoded per batch. Bounds the rotated copy of the rows, which has the padded
/// dimension: 64K rows at 768 dimensions padded to 1024 take 256 MiB.
constexpr size_t kEncodeBatchRows = 64 * 1024;

/// The rotation RaBitQ codes are computed in: three random sign flips, each followed by a fast
/// Walsh-Hadamard transform, over `dim` padded with zeros to the next power of two.
std::unique_ptr<faiss::HadamardRotation> MakeRotation(int dim);

/// Rotates one vector, `rotation.d_in` floats into `rotation.d_out`, the way
/// HadamardRotation::apply_noalloc does, bit for bit, but without its OpenMP region: a query
/// thread that never set the OpenMP thread count would start a team as wide as the machine.
void RotateOne(const faiss::HadamardRotation& rotation, const float* x, float* out);

/// Applies `transform`'s chain to one query without entering OpenMP: normalization and the
/// Hadamard rotation are done here, any other transform by faiss. Returns `x` when the chain is
/// empty, otherwise a pointer into `scratch`.
const float* ApplyChainToOne(const faiss::IndexPreTransform& transform, const float* x,
                             std::vector<float>* scratch);

/// What to multiply a query by before an inner-product search over RaBitQ codes of the rows'
/// differences to `center`. The estimates' error grows with the length of q - center, while the
/// order of the rows is the same for a query of any length: this is the length at which that
/// difference is smallest in proportion to the query. The scores come out multiplied as well.
float InnerProductQueryScale(size_t dim, const float* query, const float* center);

/// Throws unless the quantizer read from a file is one for `dim` dimensions and the index's metric
/// with codes of the size it needs: faiss searches with these fields unchecked.
void CheckQuantizer(const faiss::RaBitQuantizer& quantizer, size_t dim, faiss::MetricType metric);

/// Whether the squared length of the `dim`-dimensional row is finite: no component is NaN or
/// infinite, nor is the row too long to compute a distance to it. The codes of other rows put them
/// farther from every query than any row.
bool IsFiniteRow(const float* row, size_t dim);

/// Mean of the rows that are finite in the sense of IsFiniteRow, accumulated in double; zero when
/// there are none. Returns how many rows it averaged. Any other row would make the mean, and every
/// code computed against it, meaningless.
size_t FiniteMean(size_t n, size_t dim, const float* x, std::vector<float>* mean);

/// Rotates rows [0, n) of `x` in batches of kEncodeBatchRows and passes each to
/// `fn(first_row, num_rows, rotated_rows)`. The rotated rows are valid only during the call.
void ForEachRotatedBatch(const faiss::HadamardRotation& rotation, size_t n, const float* x,
                         const std::function<void(size_t, size_t, const float*)>& fn);

}  // namespace rabitq
}  // namespace tenann
