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
struct BlockHadamardRotation;
struct IndexHNSW;
struct RaBitQuantizer;
}  // namespace faiss

namespace tenann {
namespace rabitq {

/// Seed of the rotation's random sign flips. The file keeps it, and a reader rebuilds the signs
/// from it.
constexpr uint32_t kRotationSeed = 12345;

/// Rows rotated and encoded per batch. Bounds the rotated copy of the rows: 64K rows at 768
/// dimensions take 192 MiB.
constexpr size_t kEncodeBatchRows = 64 * 1024;

/// The rotation RaBitQ codes are computed in: three rounds of random sign flips and a fast
/// Walsh-Hadamard transform of each power-of-two block (768 is 512 + 256), with a fixed permutation
/// across the blocks between rounds. `dim` is padded with zeros, for codes of 1 bit per dimension
/// to 128 or a multiple of 256: they are compared 256 bits at a time, and what is padded makes them
/// more accurate. With more bits the padding gains next to nothing and takes as many times the
/// space, so they are padded to a multiple of 64 only. A file may hold any multiple of 64.
std::unique_ptr<faiss::BlockHadamardRotation> MakeRotation(int dim, int nbits);

/// What to multiply a query by before an inner-product search over RaBitQ codes of the rows'
/// differences to `center`. The estimates' error grows with the length of q - center, while the
/// order of the rows is the same for a query of any length: this is the length at which that
/// difference is smallest in proportion to the query. The scores come out multiplied as well.
float InnerProductQueryScale(size_t dim, const float* query, const float* center);

/// Throws unless the quantizer read from a file is one for `dim` dimensions and the index's metric
/// with codes of the size it needs: faiss searches with these fields unchecked.
void CheckQuantizer(const faiss::RaBitQuantizer& quantizer, size_t dim, faiss::MetricType metric);

/// What the RaBitQ codes of an HNSW index read from a file were computed against; null when there
/// are no rows or the storage is not RaBitQ. Throws unless the codes fit the index.
const float* CheckedCenter(const faiss::IndexHNSW& hnsw);

/// Whether the squared length of the `dim`-dimensional row is finite: no component is NaN or
/// infinite, nor is the row too long to compute a distance to it. The codes of other rows put them
/// farther from every query than any row.
bool IsFiniteRow(const float* row, size_t dim);

/// The length above which a row must not count in full in a mean the codes depend on: one row a
/// million times longer than the others would move the mean away from all of them. Four times the
/// 90th percentile of the lengths of the finite rows that are not zero: rows of embeddings all lie
/// below it. Infinite when there is no such row.
double LongRowLimit(size_t n, size_t dim, const float* x);

/// Mean of the rows that are finite in the sense of IsFiniteRow, accumulated in double; zero when
/// there are none. A row longer than LongRowLimit counts as if it were that long. Returns how many
/// rows it averaged. A row that is not finite would make the mean, and every code computed against
/// it, meaningless.
size_t FiniteMean(size_t n, size_t dim, const float* x, std::vector<float>* mean);

/// Rotates rows [0, n) of `x` in batches of kEncodeBatchRows and passes each to
/// `fn(first_row, num_rows, rotated_rows)`. The rotated rows are valid only during the call.
void ForEachRotatedBatch(const faiss::BlockHadamardRotation& rotation, size_t n, const float* x,
                         const std::function<void(size_t, size_t, const float*)>& fn);

}  // namespace rabitq
}  // namespace tenann
