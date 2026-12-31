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

#include "tenann/index/index_ivf_rabitq_reader.h"

#include <memory>

#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/impl/FaissAssert.h"
#include "faiss/impl/index_read_utils.h"
#include "faiss/impl/io.h"
#include "faiss/impl/io_macros.h"
#include "tenann/index/internal/ivf_read_util.h"

namespace tenann {

using faiss::fourcc;
using faiss::fourcc_inv_printable;

IndexIvfRaBitQReader::~IndexIvfRaBitQReader() = default;

IndexRef IndexIvfRaBitQReader::ReadIndexFile(const std::string& path) {
  if (!index_reader_options_.cache_index_block) {
    return FaissIndexReader::ReadIndexFile(path);
  }

  auto read = [this](faiss::IOReader* f, int64_t*) -> std::unique_ptr<faiss::Index> {
    // The transform chain: an IVF-RaBitQ index always has its rotation in one.
    uint32_t h;
    READ1(h);
    FAISS_THROW_IF_NOT_FMT(h == fourcc("IxPT"),
                           "an IVF-RaBitQ index starts with its transform chain (IxPT), got %s",
                           fourcc_inv_printable(h).c_str());
    auto index = ReadTransformChain(f);
    FAISS_THROW_IF_NOT_FMT(!index->chain.empty(), "invalid transform chain length %zu",
                           index->chain.size());

    // The IndexIVFRaBitQ, read as faiss reads it, except for its inverted lists.
    READ1(h);
    FAISS_THROW_IF_NOT_FMT(h == fourcc("Iwrq") || h == fourcc("Iwrr"),
                           "expected an IndexIVFRaBitQ (Iwrq or Iwrr), got %s",
                           fourcc_inv_printable(h).c_str());
    auto ivrq = std::make_unique<faiss::IndexIVFRaBitQ>();
    faiss::read_ivf_header(ivrq.get(), f);
    READ1(ivrq->rabitq.d);
    READ1(ivrq->rabitq.code_size);
    int metric_type;
    READ1(metric_type);
    ivrq->rabitq.metric_type = static_cast<faiss::MetricType>(metric_type);
    if (h == fourcc("Iwrr")) {
      READ1(ivrq->rabitq.nb_bits);
    } else {
      ivrq->rabitq.nb_bits = 1;
    }
    FAISS_THROW_IF_NOT_FMT(ivrq->rabitq.d == static_cast<size_t>(ivrq->d),
                           "RaBitQuantizer dimension mismatch: rabitq.d=%zu vs index d=%d",
                           ivrq->rabitq.d, ivrq->d);
    READ1(ivrq->code_size);
    READ1_BOOL(ivrq->by_residual);
    READ1(ivrq->qb);
    FAISS_THROW_IF_NOT_FMT(ivrq->qb <= 8, "invalid RaBitQ qb=%d (must be in [0, 8])", ivrq->qb);
    ivrq->rabitq.code_size = ivrq->rabitq.compute_code_size(ivrq->d, ivrq->rabitq.nb_bits);
    ivrq->code_size = ivrq->rabitq.code_size;
    // The lists hold, per list, the codes and then the row ids, whatever the code format is; the
    // block cache only needs the code size.
    OpenInvertedListsThroughCache(ivrq.get(), f, index_cache(), file_reader_);
    index->index = ivrq.release();
    return index;
  };
  return ReadIndexWith(path, file_reader_, IndexType::kFaissIvfRaBitQ, &read_timing_stats_, read);
}

}  // namespace tenann
