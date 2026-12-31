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

#include "tenann/index/index_ivfpq_reader.h"

#include <memory>

#include "faiss/IndexPreTransform.h"
#include "faiss/impl/FaissAssert.h"
#include "faiss/impl/index_read_utils.h"
#include "faiss/impl/io.h"
#include "faiss/impl/io_macros.h"
#include "faiss/index_io.h"
#include "tenann/common/logging.h"
#include "tenann/index/internal/index_ivfpq.h"
#include "tenann/index/internal/ivf_read_util.h"
#include "tenann/util/stop_watch.h"

namespace tenann {

using faiss::fourcc;
using faiss::fourcc_inv_printable;

namespace {

void ReadInvertedLists(IndexIvfPq* index, faiss::IOReader* f) {
  std::unique_ptr<faiss::InvertedLists> lists(
      faiss::read_InvertedLists(f, faiss::IO_FLAG_READ_ONLY));
  if (lists != nullptr) {
    FAISS_THROW_IF_NOT(lists->nlist == index->nlist);
    FAISS_THROW_IF_NOT(lists->code_size == faiss::InvertedLists::INVALID_CODE_SIZE ||
                       lists->code_size == index->code_size);
  }
  index->replace_invlists(lists.release(), /*own=*/true);
}

// The fields IndexIvfPq adds to faiss' index.
void ReadRangeSearchFields(IndexIvfPq* index, faiss::IOReader* f) {
  READ1(index->range_search_confidence);
  size_t num_invlists;
  READ1(num_invlists);
  index->reconstruction_errors.resize(num_invlists);
  for (auto& errors : index->reconstruction_errors) READVECTOR(errors);
}

}  // namespace

IndexIvfPqReader::~IndexIvfPqReader() = default;

IndexRef IndexIvfPqReader::ReadIndexFile(const std::string& path) {
  // As faiss reads an IndexIVFPQ, except for the inverted lists and the fields at the end.
  auto read_ivf_pq = [this](faiss::IOReader* f, int64_t* init_ns) {
    auto index = std::make_unique<IndexIvfPq>();
    faiss::read_ivf_header(index.get(), f);
    READ1(index->by_residual);
    READ1(index->code_size);
    faiss::read_ProductQuantizer(&index->pq, f);
    VLOG(VERBOSE_DEBUG) << "cache_index_block: " << index_reader_options_.cache_index_block;
    if (index_reader_options_.cache_index_block) {
      OpenInvertedListsThroughCache(index.get(), f, index_cache(), file_reader_);
    } else {
      ReadInvertedLists(index.get(), f);
    }

    // The table is not in the file.
    index->use_precomputed_table = 0;
    if (index->is_trained && index->by_residual) {
      MonotonicStopWatch sw;
      sw.start();
      index->precompute_table();
      sw.stop();
      *init_ns = static_cast<int64_t>(sw.elapsed_time());
    }
    ReadRangeSearchFields(index.get(), f);
    return index;
  };

  auto read = [&](faiss::IOReader* f, int64_t* init_ns) -> std::unique_ptr<faiss::Index> {
    std::unique_ptr<faiss::IndexPreTransform> with_transform;
    uint32_t h;
    READ1(h);
    if (h == fourcc("IxPT")) {
      with_transform = ReadTransformChain(f);
      READ1(h);
    }
    FAISS_THROW_IF_NOT_FMT(h == fourcc("IwPQ"), "expected an IVF-PQ index (IwPQ), got %s",
                           fourcc_inv_printable(h).c_str());
    auto index = read_ivf_pq(f, init_ns);
    if (with_transform == nullptr) return index;
    with_transform->index = index.release();
    return with_transform;
  };
  return ReadIndexWith(path, file_reader_, IndexType::kFaissIvfPq, &read_timing_stats_, read);
}

}  // namespace tenann
