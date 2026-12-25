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

#include <faiss/Index.h>
#include <faiss/IndexIVF.h>
#include <faiss/index_io.h>
#include <faiss/invlists/InvertedListsIOHook.h>
#include <faiss/invlists/OnDiskInvertedLists.h>

#include <mutex>

#include "tenann/common/json.h"
#include "tenann/index/index_cache.h"
#include "tenann/index/index_reader.h"
#include "tenann/store/index_file_reader.h"

namespace faiss {

Index* read_index_with_block_cache(const char* fname);

/// Reads an IVF-RaBitQ index (IndexPreTransform over IndexIVFRaBitQ) whose inverted lists are
/// loaded list by list into the block cache on first access. Local files need `f` to be a
/// FileIOReader named after the file; remote ones pass the reader `f` wraps as `file_reader`.
Index* read_ivf_rabitq_with_block_cache(IOReader* f, tenann::IndexCache* index_cache,
                                        tenann::IndexFileReaderPtr file_reader);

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

  // private

  // empty constructor for the I/O functions
  BlockCacheInvertedLists(tenann::IndexCache* index_cache);
};

struct BlockCacheInvertedListsIOHook : InvertedListsIOHook {
  BlockCacheInvertedListsIOHook(tenann::IndexCache* index_cache);
  void write(const InvertedLists* ils, IOWriter* f) const {}
  InvertedLists* read(IOReader* f, int io_flags) const { return nullptr; }
  InvertedLists* read_ArrayInvertedLists(IOReader* f, int io_flags, size_t nlist, size_t code_size,
                                         const std::vector<size_t>& sizes) const override;
  /// Overload that accepts an external file reader for remote file systems.
  InvertedLists* read_ArrayInvertedLists(IOReader* f, int io_flags, size_t nlist, size_t code_size,
                                         const std::vector<size_t>& sizes,
                                         tenann::IndexFileReaderPtr file_reader) const;

  tenann::IndexCache* index_cache = nullptr;
};

}  // namespace faiss

namespace tenann {

class IndexIvfPqReader : public IndexReader {
 public:
  using IndexReader::IndexReader;
  virtual ~IndexIvfPqReader();

  T_FORBID_COPY_AND_ASSIGN(IndexIvfPqReader);
  T_FORBID_MOVE(IndexIvfPqReader);

  IndexRef ReadIndexFile(const std::string& path) override;

 private:
  /// Read index file via external IndexFileReader (for remote file systems).
  IndexRef ReadIndexFileFromReader(const std::string& path);
};

}  // namespace tenann
