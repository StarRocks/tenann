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

#include <type_traits>

#include "tenann/index/parameters.h"
#include "tenann/store/index_meta.h"

namespace tenann {

#define GET_OPTIONAL_PARAM_TO(meta, target, Section, parameter_name)                 \
  if (auto parameter_name =                                                          \
          (meta)                                                                     \
              .GetOptional##Section##Param<                                          \
                  std::remove_reference_t<decltype(target)>::parameter_name##_type>( \
                  std::remove_reference_t<decltype(target)>::parameter_name##_key);  \
      parameter_name.has_value()) {                                                  \
    (target).parameter_name = parameter_name.value();                                \
  }

#define GET_REQUIRED_PARAM_TO(meta, target, Section, parameter_name)             \
  (target).parameter_name =                                                      \
      (meta)                                                                     \
          .GetRequired##Section##Param<                                          \
              std::remove_reference_t<decltype(target)>::parameter_name##_type>( \
              std::remove_reference_t<decltype(target)>::parameter_name##_key);

#define GET_OPTIONAL_COMMON_PARAM_TO(meta, target, parameter_name) \
  GET_OPTIONAL_PARAM_TO(meta, target, Common, parameter_name)
#define GET_OPTIONAL_INDEX_PARAM_TO(meta, target, parameter_name) \
  GET_OPTIONAL_PARAM_TO(meta, target, Index, parameter_name)
#define GET_OPTIONAL_SEARCH_PARAM_TO(meta, target, parameter_name) \
  GET_OPTIONAL_PARAM_TO(meta, target, Search, parameter_name)
#define GET_OPTIONAL_EXTRA_PARAM_TO(meta, target, parameter_name) \
  GET_OPTIONAL_PARAM_TO(meta, target, Extra, parameter_name)
#define GET_OPTIONAL_WRITE_INDEX_PARAM_TO(meta, target, parameter_name) \
  GET_OPTIONAL_PARAM_TO(meta, target, WriteIndex, parameter_name)
#define GET_OPTIONAL_READ_INDEX_PARAM_TO(meta, target, parameter_name) \
  GET_OPTIONAL_PARAM_TO(meta, target, ReadIndex, parameter_name)

#define GET_REQUIRED_COMMON_PARAM_TO(meta, target, parameter_name) \
  GET_REQUIRED_PARAM_TO(meta, target, Common, parameter_name)
#define GET_REQUIRED_INDEX_PARAM_TO(meta, target, parameter_name) \
  GET_REQUIRED_PARAM_TO(meta, target, Index, parameter_name)
#define GET_REQUIRED_SEARCH_PARAM_TO(meta, target, parameter_name) \
  GET_REQUIRED_PARAM_TO(meta, target, Search, parameter_name)
#define GET_REQUIRED_EXTRA_PARAM_TO(meta, target, parameter_name) \
  GET_REQUIRED_PARAM_TO(meta, target, Extra, parameter_name)
#define GET_REQUIRED_WRITE_INDEX_PARAM_TO(meta, target, parameter_name) \
  GET_REQUIRED_PARAM_TO(meta, target, WriteIndex, parameter_name)
#define GET_REQUIRED_READ_INDEX_PARAM_TO(meta, target, parameter_name) \
  GET_REQUIRED_PARAM_TO(meta, target, ReadIndex, parameter_name)

inline void FetchParameters(const IndexMeta& meta, VectorIndexCommonParams* out_params) {
  GET_REQUIRED_COMMON_PARAM_TO(meta, *out_params, dim);
  GET_REQUIRED_COMMON_PARAM_TO(meta, *out_params, metric_type);
  GET_OPTIONAL_COMMON_PARAM_TO(meta, *out_params, is_vector_normed);

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, VectorIndexExtraParams* out_params) {
  if (meta.extra_params().contains("comments")) {
    out_params->comments = meta.extra_params()["comments"];
  }
  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, FaissHnswIndexParams* out_params) {
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, M);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, efConstruction);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, quantizer);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, m_pq);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, nbits_pq);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, rabitq_nbits);

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, FaissHnswSearchParams* out_params) {
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, efSearch);
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, check_relative_distance);

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, FaissIvfPqIndexParams* out_params) {
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, nlist);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, M);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, nbits);

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, FaissIvfPqSearchParams* out_params) {
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, nprobe);
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, max_codes);
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, scan_table_threshold);
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, polysemous_ht);
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, range_search_confidence)

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, FaissIvfSqIndexParams* out_params) {
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, nlist);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, nbits);

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, FaissIvfSqSearchParams* out_params) {
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, nprobe);
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, max_codes);

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, FaissIvfRaBitQIndexParams* out_params) {
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, nlist);
  GET_OPTIONAL_INDEX_PARAM_TO(meta, *out_params, rabitq_nbits);

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, FaissIvfRaBitQSearchParams* out_params) {
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, nprobe);
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, max_codes);
  GET_OPTIONAL_SEARCH_PARAM_TO(meta, *out_params, rabitq_query_bits);

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, IndexWriterOptions* out_params) {
  GET_OPTIONAL_WRITE_INDEX_PARAM_TO(meta, *out_params, write_index_cache);
  GET_OPTIONAL_WRITE_INDEX_PARAM_TO(meta, *out_params, hnsw_int8_build);
  GET_OPTIONAL_WRITE_INDEX_PARAM_TO(meta, *out_params, emeans_epochs);
  GET_OPTIONAL_WRITE_INDEX_PARAM_TO(meta, *out_params, pipnn_fanout);
  GET_OPTIONAL_WRITE_INDEX_PARAM_TO(meta, *out_params, pipnn_candidates);
  GET_OPTIONAL_WRITE_INDEX_PARAM_TO(meta, *out_params, pipnn_min_rows);
  out_params->pipnn_requested = meta.index_writer_options().contains("pipnn_fanout") &&
                                meta.index_writer_options().contains("pipnn_candidates") &&
                                out_params->pipnn_fanout > 0 && out_params->pipnn_candidates > 0;
  if (meta.index_writer_options().contains("custom_cache_key")) {
    out_params->custom_cache_key = meta.index_writer_options()["custom_cache_key"];
  }
  if (meta.index_writer_options().contains("cosine_backend")) {
    out_params->cosine_backend = meta.index_writer_options()["cosine_backend"];
  }

  out_params->Validate();
}

inline void FetchParameters(const IndexMeta& meta, IndexReaderOptions* out_params) {
  GET_OPTIONAL_READ_INDEX_PARAM_TO(meta, *out_params, cache_index_file);
  if (meta.index_reader_options().contains("custom_cache_key")) {
    out_params->custom_cache_key = meta.index_reader_options()["custom_cache_key"];
  }
  GET_OPTIONAL_READ_INDEX_PARAM_TO(meta, *out_params, force_read_and_overwrite_cache);
  GET_OPTIONAL_READ_INDEX_PARAM_TO(meta, *out_params, cache_index_block);

  out_params->Validate();
}

}  // namespace tenann
