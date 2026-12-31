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

#include "tenann/index/internal/ivf_read_util.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <vector>

#include "faiss/VectorTransform.h"
#include "faiss/impl/FaissAssert.h"
#include "faiss/impl/FaissException.h"
#include "faiss/impl/io_macros.h"
#include "faiss/index_io.h"
#include "tenann/common/logging.h"
#include "tenann/index/faiss_io_reader_adapter.h"
#include "tenann/index/internal/block_cache_inverted_lists.h"
#include "tenann/util/defer.h"
#include "tenann/util/stop_watch.h"

namespace tenann {

using faiss::fourcc;
using faiss::fourcc_inv_printable;

IndexRef ReadIndexWith(const std::string& path, const IndexFileReaderPtr& file_reader,
                       IndexType index_type, IndexReadTimingStats* stats,
                       const std::function<std::unique_ptr<faiss::Index>(faiss::IOReader* f,
                                                                         int64_t* init_ns)>& read) {
  MonotonicStopWatch total_sw;
  total_sw.start();
  std::unique_ptr<faiss::Index> index;
  int64_t init_ns = 0;
  try {
    if (file_reader != nullptr) {
      FaissIOReaderAdapter reader(file_reader);
      index = read(&reader, &init_ns);
      total_sw.stop();
      // Clamped: per-call stopwatch overhead can put the I/O time slightly above the total.
      const auto io_ns = static_cast<int64_t>(reader.io_time_ns());
      stats->read_file_ns += io_ns;
      stats->init_index_ns +=
          std::max<int64_t>(0, static_cast<int64_t>(total_sw.elapsed_time()) - io_ns);
    } else {
      FILE* file = fopen(path.c_str(), "rb");
      T_LOG_IF(ERROR, file == nullptr)
          << "could not open [" << path << "] for reading: " << strerror(errno);
      Defer defer([file]() { fclose(file); });
      faiss::FileIOReader reader(file);
      reader.name = path;
      index = read(&reader, &init_ns);
      total_sw.stop();
      stats->init_index_ns += init_ns;
      stats->read_file_ns +=
          std::max<int64_t>(0, static_cast<int64_t>(total_sw.elapsed_time()) - init_ns);
    }
  } catch (faiss::FaissException& e) {
    T_LOG(ERROR) << e.what();
  }
  return std::make_shared<Index>(index.release(), index_type,
                                 [](void* p) { delete static_cast<faiss::Index*>(p); });
}

// As faiss reads it; its function is not public.
static void ReadIndexHeader(faiss::Index* index, faiss::IOReader* f) {
  READ1(index->d);
  READ1(index->ntotal);
  faiss::idx_t dummy;
  READ1(dummy);
  READ1(dummy);
  READ1(index->is_trained);
  READ1(index->metric_type);
  if (index->metric_type > 1) {
    READ1(index->metric_arg);
  }
  index->verbose = false;
}

std::unique_ptr<faiss::IndexPreTransform> ReadTransformChain(faiss::IOReader* f) {
  auto index = std::make_unique<faiss::IndexPreTransform>();
  index->own_fields = true;
  ReadIndexHeader(index.get(), f);
  int nt;
  READ1(nt);
  for (int i = 0; i < nt; i++) {
    index->chain.push_back(faiss::read_VectorTransform(f));
  }
  return index;
}

static std::vector<size_t> ReadListSizes(size_t nlist, faiss::IOReader* f) {
  std::vector<size_t> sizes(nlist);
  uint32_t h;
  READ1(h);
  if (h == fourcc("full")) {
    READVECTOR(sizes);
    FAISS_THROW_IF_NOT(sizes.size() == nlist);
    return sizes;
  }
  FAISS_THROW_IF_NOT_FMT(h == fourcc("sprs"), "list_type %ud (\"%s\") not recognized", h,
                         fourcc_inv_printable(h).c_str());
  // Pairs of a list and its size; the other lists are empty.
  std::vector<size_t> pairs;
  READVECTOR(pairs);
  FAISS_THROW_IF_NOT(pairs.size() % 2 == 0);
  for (size_t i = 0; i < pairs.size(); i += 2) {
    FAISS_THROW_IF_NOT(pairs[i] < nlist);
    sizes[pairs[i]] = pairs[i + 1];
  }
  return sizes;
}

void OpenInvertedListsThroughCache(faiss::IndexIVF* ivf, faiss::IOReader* f,
                                   IndexCache* index_cache, const IndexFileReaderPtr& file_reader) {
  uint32_t h;
  READ1(h);
  FAISS_THROW_IF_NOT_FMT(h == fourcc("ilar"),
                         "only ArrayInvertedLists (ilar) can be read through the cache, got %s",
                         fourcc_inv_printable(h).c_str());
  size_t nlist, code_size;
  READ1(nlist);
  READ1(code_size);
  FAISS_THROW_IF_NOT(nlist == ivf->nlist);
  FAISS_THROW_IF_NOT(code_size == ivf->code_size);
  const auto sizes = ReadListSizes(nlist, f);
  auto lists =
      faiss::OpenBlockCacheInvertedLists(f, nlist, code_size, sizes, index_cache, file_reader);
  ivf->replace_invlists(lists.release(), /*own=*/true);
}

}  // namespace tenann
