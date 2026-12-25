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

#include "tenann/index/faiss_index_reader.h"

#include "tenann/index/internal/sq8_fold.h"
#include <algorithm>

#include "faiss/Index.h"
#include "faiss/impl/FaissException.h"
#include "faiss/impl/zerocopy_io.h"
#include "faiss/index_io.h"
#include "tenann/common/logging.h"
#include "tenann/index/faiss_io_reader_adapter.h"
#include "tenann/util/stop_watch.h"

namespace tenann {

FaissIndexReader::~FaissIndexReader() = default;

IndexRef FaissIndexReader::ReadIndexFile(const std::string& path) {
  try {
    faiss::Index* raw_index = nullptr;

    MonotonicStopWatch total_sw;
    total_sw.start();
    if (file_reader_) {
      auto zc = file_reader_->TryGetZeroCopyBuffer();
      if (zc.data != nullptr && zc.size > 0) {
        // The reader already staged the whole file, so FAISS can view the bytes instead
        // of copying them into its own arrays. The caller timed the fetch; everything
        // measured here is deserialization proper.
        faiss::ZeroCopyIOReader io_reader(zc.data, static_cast<size_t>(zc.size));
        raw_index = faiss::read_index(&io_reader, faiss::IO_FLAG_READ_ONLY);
        FoldSq8Storage(raw_index);
        total_sw.stop();
        read_timing_stats_.init_index_ns += static_cast<int64_t>(total_sw.elapsed_time());
        // The index holds views into the staged buffer, so the owner token has to outlive
        // it; the deleter carries it. The buffer is also the index's real footprint, which
        // the type-based heuristic cannot see through a view.
        return std::make_shared<Index>(
            raw_index, (IndexType)index_meta_.index_type(),
            [owner = zc.owner](void* index) { delete static_cast<faiss::Index*>(index); },
            static_cast<size_t>(zc.size));
      }
      // Use external file reader (for remote file systems).
      // Cannot use MMAP with remote FS, use IO_FLAG_READ_ONLY instead.
      FaissIOReaderAdapter io_reader(file_reader_);
      raw_index = faiss::read_index(&io_reader, faiss::IO_FLAG_READ_ONLY);
        FoldSq8Storage(raw_index);
      total_sw.stop();
      // io_reader tracks cumulative I/O time inside Read() calls.
      // Subtract in signed int64_t and clamp at 0: per-call stopwatch overhead
      // can push io_time_ns slightly above total_sw.elapsed_time().
      const int64_t total_ns = static_cast<int64_t>(total_sw.elapsed_time());
      const int64_t io_ns = static_cast<int64_t>(io_reader.io_time_ns());
      read_timing_stats_.read_file_ns += io_ns;
      read_timing_stats_.init_index_ns += std::max<int64_t>(0, total_ns - io_ns);
    } else {
      // Local file path: use MMAP for best performance.
      // MMAP makes disk I/O lazy (page faults), so we report total time as read_file_ns.
      raw_index = faiss::read_index(path.c_str(), faiss::IO_FLAG_MMAP);
      FoldSq8Storage(raw_index);
      total_sw.stop();
      read_timing_stats_.read_file_ns += static_cast<int64_t>(total_sw.elapsed_time());
    }

    return std::make_shared<Index>(raw_index,  //
                                   (IndexType)index_meta_.index_type(),
                                   [](void* index) { delete static_cast<faiss::Index*>(index); });
  } catch (faiss::FaissException& e) {
    T_LOG(ERROR) << e.what();
  }
  return nullptr;
}

}  // namespace tenann
