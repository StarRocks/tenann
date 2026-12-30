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

#include <limits.h>
#include <stddef.h>

#include <string>

#include "tenann/common/error.h"
#include "tenann/common/logging.h"

#define DEFINE_PARAM(type, key, default_value)                                  \
  using key##_type = type;                                                      \
  static constexpr const char* key##_key = #key;                                \
  static constexpr const type key##_default = static_cast<type>(default_value); \
  type key = static_cast<type>(default_value);

#define ASSERT_PARAM_IN_RANGE(param, min, max)                                      \
  if ((param) < (min) || (param) > (max)) {                                         \
    T_LOG(ERROR) << #param << " should in range [" << (min) << "," << (max) << "]"; \
  }

/// These two macros serve as document purposes to help users and developers understand a parameter
/// is required or not. They share the exactly same implementation,
#define DEFINE_OPTIONAL_PARAM(type, key, default_value) DEFINE_PARAM(type, key, default_value)
#define DEFINE_REQUIRED_PRARM(type, key, default_value) DEFINE_PARAM(type, key, default_value)

namespace tenann {

struct VectorIndexCommonParams {
  DEFINE_REQUIRED_PRARM(int, dim, 0);
  DEFINE_REQUIRED_PRARM(int, metric_type, 0);
  DEFINE_OPTIONAL_PARAM(bool, is_vector_normed, false);

  void Validate() {
    ASSERT_PARAM_IN_RANGE(dim, 1, 65536);
    ASSERT_PARAM_IN_RANGE(metric_type, 0, 4);
  }
};

struct VectorIndexExtraParams {
  std::string comments = "";

  void Validate() {}
};

/** Parameters for Faiss IVF-PQ */
struct FaissIvfPqIndexParams {
  DEFINE_OPTIONAL_PARAM(size_t, nlist, 16);
  DEFINE_OPTIONAL_PARAM(size_t, M, 2);
  DEFINE_OPTIONAL_PARAM(size_t, nbits, 8);

  void Validate() {
    ASSERT_PARAM_IN_RANGE(nlist, 1, INT_MAX);
    ASSERT_PARAM_IN_RANGE(M, 1, INT_MAX);
    ASSERT_PARAM_IN_RANGE(nbits, 8, 32);
  }
};

struct FaissIvfPqSearchParams {
  DEFINE_OPTIONAL_PARAM(size_t, nprobe, 1);
  DEFINE_OPTIONAL_PARAM(size_t, max_codes, 0);
  DEFINE_OPTIONAL_PARAM(size_t, scan_table_threshold, 0);
  DEFINE_OPTIONAL_PARAM(int, polysemous_ht, 0);
  DEFINE_OPTIONAL_PARAM(float, range_search_confidence, 0);

  void Validate() {
    ASSERT_PARAM_IN_RANGE(nprobe, 1, INT_MAX);
    ASSERT_PARAM_IN_RANGE(range_search_confidence, 0, 1);
  }
};

/** Parameters for Faiss IVF-SQ. */
struct FaissIvfSqIndexParams {
  DEFINE_OPTIONAL_PARAM(size_t, nlist, 16);
  // Number of bits used by the scalar quantizer. IVF-SQ supports SQ4 and SQ8.
  DEFINE_OPTIONAL_PARAM(size_t, nbits, 8);

  void Validate() {
    ASSERT_PARAM_IN_RANGE(nlist, 1, INT_MAX);
    T_CHECK(nbits == 4 || nbits == 8) << "nbits must be either 4 or 8 for IVF-SQ";
  }
};

/** Search parameters shared by Faiss IVF-SQ top-k and range search. */
struct FaissIvfSqSearchParams {
  DEFINE_OPTIONAL_PARAM(size_t, nprobe, 1);
  DEFINE_OPTIONAL_PARAM(size_t, max_codes, 0);

  void Validate() { ASSERT_PARAM_IN_RANGE(nprobe, 1, INT_MAX); }
};

/// The most bits RaBitQ codes may hold per (rotated) dimension. faiss could store 9.
constexpr int kMaxRaBitQBits = 8;

struct FaissIvfRaBitQIndexParams {
  DEFINE_OPTIONAL_PARAM(size_t, nlist, 16);
  // Bits stored per (rotated) dimension. With more than 1, a scan estimates a row's distance by the
  // first bit of each dimension and reads the others only if the row can still be a result.
  DEFINE_OPTIONAL_PARAM(int, rabitq_nbits, 1);

  void Validate() {
    ASSERT_PARAM_IN_RANGE(nlist, 1, INT_MAX);
    T_CHECK(rabitq_nbits >= 1 && rabitq_nbits <= kMaxRaBitQBits)
        << "rabitq_nbits should be in [1, " << kMaxRaBitQBits << "], got " << rabitq_nbits;
  }
};

/// Bits the query is quantized to when it is compared with RaBitQ codes by the first bit of each
/// dimension. HNSW takes them from the file, which records them; an IVF search may ask for others.
constexpr int kRaBitQQueryBits = 4;

struct FaissIvfRaBitQSearchParams {
  DEFINE_OPTIONAL_PARAM(size_t, nprobe, 1);
  DEFINE_OPTIONAL_PARAM(size_t, max_codes, 0);
  // Bits the query is quantized to for the estimates by the first bit of each dimension; 0 leaves
  // it float, which is slower. The estimates' error bound leaves the rounding of the query out: with
  // rabitq_nbits above 1, a query of 1 or 2 bits can miss rows by it.
  DEFINE_OPTIONAL_PARAM(int, rabitq_query_bits, kRaBitQQueryBits);

  void Validate() {
    ASSERT_PARAM_IN_RANGE(nprobe, 1, INT_MAX);
    T_CHECK(rabitq_query_bits >= 0 && rabitq_query_bits <= 8)
        << "rabitq_query_bits should be in [0, 8], got " << rabitq_query_bits;
  }
};

/**
 * Scalar/Product quantizer type for HNSW index.
 * Used by FaissHnswIndexParams::quantizer.
 *
 * - kFlat: no quantization, store raw float32 vectors (default, equivalent to HNSWFlat).
 * - kSQ4:  4-bit scalar quantization (ScalarQuantizer::QT_4bit).
 * - kSQ8:  8-bit scalar quantization (ScalarQuantizer::QT_8bit).
 * - kPQ:   Product quantization with m_pq sub-quantizers and nbits_pq bits each.
 * - kRaBitQ: RaBitQ, rabitq_nbits per dimension of the rotated rows.
 */
enum class ScalarQuantizerType : int {
  kFlat = 0,
  kSQ4 = 1,
  kSQ8 = 2,
  kPQ = 3,
  kRaBitQ = 4,
};

/** Parameters for faiss HNSW */
struct FaissHnswIndexParams {
  DEFINE_OPTIONAL_PARAM(int, M, 16);
  DEFINE_OPTIONAL_PARAM(int, efConstruction, 40);
  // Quantizer type (see ScalarQuantizerType). 0 (Flat) means no quantization.
  DEFINE_OPTIONAL_PARAM(int, quantizer, 0);
  // PQ parameters, only used when quantizer == kPQ.
  // m_pq: number of PQ sub-quantizers. Must divide `dim`.
  DEFINE_OPTIONAL_PARAM(int, m_pq, 0);
  // nbits_pq: number of bits per PQ sub-quantizer code, in [4, 16].
  DEFINE_OPTIONAL_PARAM(int, nbits_pq, 8);
  // RaBitQ: bits stored per (rotated) dimension, only used when quantizer == kRaBitQ. With more than
  // 1, a search estimates a row's distance by the first bit of each dimension and reads the others
  // only if the row can still be a result.
  DEFINE_OPTIONAL_PARAM(int, rabitq_nbits, 1);

  void Validate() {
    ASSERT_PARAM_IN_RANGE(M, 1, 65536);
    ASSERT_PARAM_IN_RANGE(efConstruction, 1, 65536);
    ASSERT_PARAM_IN_RANGE(quantizer, 0, 4);
    if (quantizer == static_cast<int>(ScalarQuantizerType::kRaBitQ)) {
      T_CHECK(rabitq_nbits >= 1 && rabitq_nbits <= kMaxRaBitQBits)
          << "rabitq_nbits should be in [1, " << kMaxRaBitQBits << "], got " << rabitq_nbits;
    }
    if (quantizer == static_cast<int>(ScalarQuantizerType::kPQ)) {
      ASSERT_PARAM_IN_RANGE(m_pq, 1, 1024);
      ASSERT_PARAM_IN_RANGE(nbits_pq, 4, 16);
    }
  }
};

struct FaissHnswSearchParams {
  DEFINE_OPTIONAL_PARAM(int, efSearch, 16);
  DEFINE_OPTIONAL_PARAM(bool, check_relative_distance, true);

  void Validate() { ASSERT_PARAM_IN_RANGE(efSearch, 1, INT_MAX); }
};

struct IndexWriterOptions {
  DEFINE_OPTIONAL_PARAM(bool, write_index_cache, false);
  // HNSW Flat and PQ: build-time distances (L2 or inner product) on an 8-bit copy of the rows; the
  // stored vectors stay float.
  DEFINE_OPTIONAL_PARAM(bool, hnsw_int8_build, true);
  // IVF: when positive, train the coarse centroids with this many passes of e-means instead of
  // faiss k-means (spherical e-means for cosine). The file format and search are the same.
  DEFINE_OPTIONAL_PARAM(int, emeans_epochs, 0);
  // HNSW: build the graph over all rows in one batch (PiPNN) instead of row by row. Requested by
  // giving both pipnn_fanout and pipnn_candidates above 0; see FaissHnswIndexBuilder for when it
  // applies.
  // - pipnn_fanout: the most blocks a row is put in, the fan-outs of the partition's two levels
  //   multiplied: 3..255, rounded to a multiple of 3, which is the second level's. First-level
  //   groups that fit a block already are not split 3 ways again, so a row is in fewer blocks, by
  //   more the smaller the value: on 100,000 rows in 67 at 72, 41 at 48, 22 at 30, 6.1 at 12 and
  //   2.4 at 6.
  // - pipnn_candidates: candidate pool per row, 1..255. It has to grow with the fanout: a small
  // pool
  //   filled from many blocks holds the very nearest rows only, and the links chosen from them are
  //   fewer. On 12,000 rows, M 16, recall at efSearch 16 is 99.3% with 48 and 48, 91.5% with a
  //   fanout of 255 and 48, and 99.4% with 255 and 96.
  // - pipnn_min_rows: with fewer rows than this the graph is built by insertion.
  bool pipnn_requested = false;
  DEFINE_OPTIONAL_PARAM(int, pipnn_fanout, 0);
  DEFINE_OPTIONAL_PARAM(int, pipnn_candidates, 0);
  DEFINE_OPTIONAL_PARAM(int, pipnn_min_rows, 0);
  std::string custom_cache_key = "";
  std::string cosine_backend = "l2";

  void Validate() {
    T_CHECK(cosine_backend == "l2" || cosine_backend == "inner_product")
        << "cosine_backend must be l2 or inner_product";
  }
};

struct IndexReaderOptions {
  DEFINE_OPTIONAL_PARAM(bool, cache_index_file, false);
  std::string custom_cache_key = "";
  DEFINE_OPTIONAL_PARAM(bool, force_read_and_overwrite_cache, false);
  DEFINE_OPTIONAL_PARAM(bool, cache_index_block, false);

  void Validate() {}
};

}  // namespace tenann
