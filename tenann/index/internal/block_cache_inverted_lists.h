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

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "faiss/impl/io.h"
#include "faiss/invlists/InvertedLists.h"
#include "faiss/invlists/OnDiskInvertedLists.h"
#include "tenann/common/logging.h"
#include "tenann/index/index_cache.h"
#include "tenann/store/index_file_reader.h"

namespace faiss {

/// The inverted lists of an index file, each read into the index cache when it is first needed.
struct BlockCacheInvertedLists : InvertedLists {
  using List = OnDiskOneList;

  // size nlist
  std::vector<List> lists;
  std::vector<std::string> cache_keys;
  mutable std::vector<size_t> offset_difference;
  /// Keep references to cache handles, otherwise the allocated memory may be clean
  mutable std::vector<tenann::IndexCacheHandle> cache_handles;
  /// Note that this class may be accessed by multiple threads,
  /// therefore we keep a lock for every inverted list
  mutable std::vector<std::mutex> invlist_locks;

  std::string filename;
  size_t one_entry_size;
  size_t totsize;
  size_t start_offset;       // inserted lists start offset
  size_t block_size = 4096;  // block size
  bool read_only;            /// are inverted lists mapped read-only
  int fd = -1;
  tenann::IndexCache* index_cache = nullptr;
  /// Optional external file reader for remote file systems.
  /// When set, reads go through this reader instead of POSIX fd.
  tenann::IndexFileReaderPtr file_reader;

  BlockCacheInvertedLists(size_t nlist, size_t code_size, const char* filename,
                          tenann::IndexCache* index_cache);

  size_t list_size(size_t list_no) const override;
  /// Estimate resident metadata only. Per-list buffers are owned and charged
  /// by their individual cache entries.
  size_t EstimateMemoryUsage() const;
  const uint8_t* get_ptr(size_t list_no) const;
  const uint8_t* get_codes(size_t list_no) const override;
  const idx_t* get_ids(size_t list_no) const override;

  size_t add_entries(size_t list_no, size_t n_entry, const idx_t* ids, const uint8_t* code) {
    T_LOG(ERROR) << "add_entries not implemented";
    return 0;
  }

  void update_entries(size_t list_no, size_t offset, size_t n_entry, const idx_t* ids,
                      const uint8_t* code) {
    T_LOG(ERROR) << "update_entries not implemented";
  }

  void resize(size_t list_no, size_t new_size) { T_LOG(ERROR) << "resize not implemented"; }

  ~BlockCacheInvertedLists() override;
};

/// Returns the lists of `sizes` rows that start at the position of `f`, and moves on to their end
/// without reading them. `f` is a FaissIOReaderAdapter of `file_reader`, or if that is null a
/// FileIOReader named after its file.
std::unique_ptr<BlockCacheInvertedLists> OpenBlockCacheInvertedLists(
    IOReader* f, size_t nlist, size_t code_size, const std::vector<size_t>& sizes,
    tenann::IndexCache* index_cache, tenann::IndexFileReaderPtr file_reader);

}  // namespace faiss
