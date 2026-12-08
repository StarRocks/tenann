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

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>

#include "faiss/Index.h"
#include "faiss/impl/FaissException.h"
#include "faiss/impl/io.h"
#include "tenann/common/logging.h"
#include "tenann/index/faiss_io_reader_adapter.h"
#include "tenann/index/index_ivfpq_reader.h"
#include "tenann/util/defer.h"
#include "tenann/util/stop_watch.h"

namespace tenann {

IndexIvfRaBitQReader::~IndexIvfRaBitQReader() = default;

IndexRef IndexIvfRaBitQReader::ReadIndexFile(const std::string& path) {
  if (!index_reader_options_.cache_index_block) {
    return FaissIndexReader::ReadIndexFile(path);
  }

  auto make_index = [](faiss::Index* index) {
    return std::make_shared<Index>(index, IndexType::kFaissIvfRaBitQ,
                                   [](void* p) { delete static_cast<faiss::Index*>(p); });
  };
  MonotonicStopWatch total_sw;
  total_sw.start();
  try {
    if (file_reader_) {
      FaissIOReaderAdapter reader(file_reader_);
      faiss::Index* index =
          faiss::read_ivf_rabitq_with_block_cache(&reader, index_cache(), file_reader_);
      total_sw.stop();
      // Clamped: per-call stopwatch overhead can put the I/O time slightly above the total.
      const int64_t total_ns = static_cast<int64_t>(total_sw.elapsed_time());
      const int64_t io_ns = static_cast<int64_t>(reader.io_time_ns());
      read_timing_stats_.read_file_ns += io_ns;
      read_timing_stats_.init_index_ns += std::max<int64_t>(0, total_ns - io_ns);
      return make_index(index);
    }

    FILE* file = fopen(path.c_str(), "rb");
    Defer defer([file]() {
      if (file != nullptr) fclose(file);
    });
    T_LOG_IF(ERROR, file == nullptr)
        << "could not open [" << path << "] for reading: " << strerror(errno);
    faiss::FileIOReader reader(file);
    reader.name = path;
    faiss::Index* index = faiss::read_ivf_rabitq_with_block_cache(&reader, index_cache(), nullptr);
    total_sw.stop();
    read_timing_stats_.read_file_ns += static_cast<int64_t>(total_sw.elapsed_time());
    return make_index(index);
  } catch (faiss::FaissException& e) {
    T_LOG(ERROR) << e.what();
  }
  return nullptr;
}

}  // namespace tenann
