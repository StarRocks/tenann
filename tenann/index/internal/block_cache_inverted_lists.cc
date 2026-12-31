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

#include "tenann/index/internal/block_cache_inverted_lists.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "faiss/impl/FaissAssert.h"
#include "tenann/index/faiss_io_reader_adapter.h"
#include "tenann/index/index.h"

namespace faiss {

#define INVALID_OFFSET (size_t)(-1)

namespace {

constexpr size_t AlignUp(size_t value, size_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

static_assert(alignof(std::max_align_t) >= alignof(idx_t),
              "malloc must return pointers at least aligned for faiss::idx_t");

}  // namespace

BlockCacheInvertedLists::BlockCacheInvertedLists(size_t nlist, size_t code_size,
                                                 const char* filename,
                                                 tenann::IndexCache* index_cache)
    : InvertedLists(nlist, code_size),
      lists(nlist),
      cache_keys(nlist),
      offset_difference(nlist),
      cache_handles(nlist),
      invlist_locks(nlist),
      filename(filename),
      totsize(0),
      index_cache(index_cache) {
  // slots starts empty
}

BlockCacheInvertedLists::~BlockCacheInvertedLists() {
  // close file (only if using local fd)
  if (fd != -1) {
    close(fd);
  }
}

size_t BlockCacheInvertedLists::list_size(size_t list_no) const { return lists[list_no].size; }

size_t BlockCacheInvertedLists::EstimateMemoryUsage() const {
  size_t mem_usage = sizeof(*this);
  mem_usage += lists.capacity() * sizeof(List);
  mem_usage += cache_keys.capacity() * sizeof(std::string);
  for (const auto& cache_key : cache_keys) {
    mem_usage += cache_key.capacity();
  }
  mem_usage += offset_difference.capacity() * sizeof(size_t);
  mem_usage += cache_handles.capacity() * sizeof(tenann::IndexCacheHandle);
  mem_usage += invlist_locks.capacity() * sizeof(std::mutex);
  mem_usage += filename.capacity();
  return mem_usage;
}

const uint8_t* BlockCacheInvertedLists::get_ptr(size_t list_no) const {
  T_CHECK(index_cache != nullptr)
      << "IndexCache not injected. "
      << "Call tenann::SetGlobalIndexCache() during process initialization "
      << "before constructing readers/searchers.";
  T_CHECK(list_no < nlist);
  // Keep lookup, load, and insert in one per-list critical section. IndexCache
  // implementations are not required to single-flight concurrent misses.
  std::lock_guard<std::mutex> guard(invlist_locks[list_no]);
  const size_t codes_offset = file_reader ? 0 : offset_difference[list_no];
  tenann::IndexCacheHandle* cache_handle = &cache_handles[list_no];
  auto found = index_cache->Lookup(cache_keys[list_no], cache_handle);
  if (found) {
    VLOG(VERBOSE_DEBUG) << "   hit cache, cache_key: " << cache_keys[list_no].c_str();
    auto start_ptr = static_cast<uint8_t*>(cache_handle->index_ref()->index_raw());
    return start_ptr + codes_offset;
  }

  // read file and insert

  // Calculate the offset and size for the specific list
  const size_t offset = lists[list_no].offset;
  const size_t list_entries = lists[list_no].size;
  const size_t size = list_entries * one_entry_size;
  const size_t codes_bytes = code_size * lists[list_no].capacity;
  const bool has_ids = list_entries > 0 && one_entry_size == code_size + sizeof(idx_t) &&
                       lists[list_no].capacity == list_entries;
  const size_t ids_bytes = has_ids ? list_entries * sizeof(idx_t) : 0;
  const size_t raw_ids_offset = codes_offset + codes_bytes;
  const size_t aligned_ids_offset =
      has_ids ? AlignUp(raw_ids_offset, alignof(idx_t)) : raw_ids_offset;
  const size_t ids_padding = aligned_ids_offset - raw_ids_offset;

  ssize_t read_bytes = 0;
  size_t allocated_bytes = 0;
  std::unique_ptr<void, decltype(&free)> buffer(nullptr, &free);

  if (file_reader) {
    // ---- Remote file system path: use IndexFileReader::ReadAt ----
    // No O_DIRECT alignment is needed for remote FS, but reserve padding so
    // the trailing idx_t array sits on an alignof(idx_t) boundary.
    allocated_bytes = size + ids_padding;
    buffer.reset(malloc(allocated_bytes));
    FAISS_THROW_IF_NOT_FMT(buffer != nullptr, "malloc(%zu) failed", allocated_bytes);

    read_bytes = file_reader->ReadAt(offset, buffer.get(), size);
    FAISS_THROW_IF_NOT_FMT(read_bytes == static_cast<ssize_t>(size),
                           "ReadAt: read_bytes: %zd, expected: %zu", read_bytes, size);
  } else {
    // ---- Local file system path: original POSIX O_DIRECT logic ----

    // Align the offset to the block size
    const size_t aligned_offset = (offset / block_size) * block_size;

    // Adjust the size to read to include the data from the aligned offset
    const size_t aligned_size = ((codes_offset + size + block_size - 1) / block_size) * block_size;
    const size_t required_bytes = has_ids ? aligned_ids_offset + ids_bytes : codes_offset + size;
    allocated_bytes = std::max(aligned_size, required_bytes);

    // Allocate aligned memory
    void* aligned_buffer = nullptr;
    const size_t alloc_alignment = std::max(block_size, alignof(idx_t));
    int err = posix_memalign(&aligned_buffer, alloc_alignment, allocated_bytes);
    FAISS_THROW_IF_NOT_FMT(err == 0, "posix_memalign error: %d", err);
    buffer.reset(aligned_buffer);

    size_t remaining_size = totsize - aligned_offset;
    size_t expected_read_size = std::min(remaining_size, aligned_size);
    do {
      read_bytes = pread(fd, buffer.get(), aligned_size, aligned_offset);
    } while (read_bytes == -1 && errno == EINTR);
    FAISS_THROW_IF_NOT_FMT(read_bytes == expected_read_size,
                           "pread: read_bytes: %zd, expected_read_size: %zu, error: %s", read_bytes,
                           expected_read_size, strerror(errno));
  }

  // Shift the trailing idx_t array onto an 8-byte boundary within the cached
  // buffer so get_ids() always returns a properly aligned const idx_t*.
  if (has_ids && ids_padding > 0) {
    auto* raw_buf = static_cast<uint8_t*>(buffer.get());
    std::memmove(raw_buf + aligned_ids_offset, raw_buf + raw_ids_offset, ids_bytes);
    std::memset(raw_buf + raw_ids_offset, 0, ids_padding);
  }

  auto index_ref = std::make_shared<tenann::Index>(
      buffer.get(), tenann::IndexType::kFaissIvfPqOneInvertedList, [](void* index) { free(index); },
      /*explicit_bytes=*/allocated_bytes);
  buffer.release();

  index_cache->Insert(cache_keys[list_no], index_ref, cache_handle);

  VLOG(VERBOSE_DEBUG) << "insert cache, cache_key: " << cache_keys[list_no].c_str();

  auto start_ptr = static_cast<uint8_t*>(cache_handle->index_ref()->index_raw());
  return start_ptr + codes_offset;
}

const uint8_t* BlockCacheInvertedLists::get_codes(size_t list_no) const {
  if (lists[list_no].offset == INVALID_OFFSET) {
    return nullptr;
  }
  const uint8_t* ret = get_ptr(list_no);

  return ret;
}

const idx_t* BlockCacheInvertedLists::get_ids(size_t list_no) const {
  T_CHECK(list_no < nlist);
  if (lists[list_no].offset == INVALID_OFFSET || lists[list_no].size == 0) {
    return nullptr;
  }
  T_CHECK_EQ(one_entry_size, code_size + sizeof(idx_t));
  T_CHECK_EQ(lists[list_no].capacity, lists[list_no].size);

  const uint8_t* codes_ptr = get_ptr(list_no);
  const size_t codes_offset = file_reader ? 0 : offset_difference[list_no];
  const size_t codes_bytes = code_size * lists[list_no].capacity;
  const size_t aligned_ids_offset = AlignUp(codes_offset + codes_bytes, alignof(idx_t));
  const size_t ids_rel_offset = aligned_ids_offset - codes_offset;
  return static_cast<const idx_t*>(static_cast<const void*>(codes_ptr + ids_rel_offset));
}

// Only the list sizes are read with the header. Without this check a list cut off with the end of
// its file would be read later, from beyond that end.
static void CheckListFits(const BlockCacheInvertedLists& lists, size_t list_no) {
  const auto& l = lists.lists[list_no];
  FAISS_THROW_IF_NOT_FMT(
      lists.one_entry_size > lists.code_size && l.offset <= lists.totsize &&
          l.size <= (lists.totsize - l.offset) / lists.one_entry_size,
      "%s is cut off or corrupt: list %zd of %zd rows at %zd does not fit in %zd bytes",
      lists.filename.c_str(), list_no, l.size, l.offset, lists.totsize);
}

std::unique_ptr<BlockCacheInvertedLists> OpenBlockCacheInvertedLists(
    IOReader* f, size_t nlist, size_t code_size, const std::vector<size_t>& sizes,
    tenann::IndexCache* index_cache, tenann::IndexFileReaderPtr file_reader) {
  auto lists =
      std::make_unique<BlockCacheInvertedLists>(nlist, code_size, f->name.c_str(), index_cache);
  lists->read_only = true;
  lists->file_reader = file_reader;
  lists->one_entry_size = sizeof(idx_t) + code_size;

  // The cache key of a list is hash(filename) + version of the file + list number.
  std::string version;
  FILE* file = nullptr;
  if (file_reader != nullptr) {
    auto* adapter = dynamic_cast<tenann::FaissIOReaderAdapter*>(f);
    FAISS_THROW_IF_NOT_MSG(adapter,
                           "a file reader is only supported with its FaissIOReaderAdapter");
    lists->start_offset = adapter->bytes_read();
    lists->totsize = file_reader->GetSize();
    // There is no modification time.
    version = std::to_string(lists->totsize);
  } else {
    auto* reader = dynamic_cast<FileIOReader*>(f);
    FAISS_THROW_IF_NOT_MSG(reader, "only supported for File objects");
    file = reader->f;
    lists->start_offset = ftell(file);
    lists->fd = open(f->name.c_str(), O_RDONLY | O_DIRECT);
    FAISS_THROW_IF_NOT_FMT(lists->fd != -1, "could not open file %s with O_DIRECT: %s",
                           f->name.c_str(), strerror(errno));
    struct stat buf;
    FAISS_THROW_IF_NOT_FMT(fstat(fileno(file), &buf) == 0, "fstat failed: %s", strerror(errno));
    lists->totsize = buf.st_size;
    version = std::to_string(buf.st_mtime);
  }
  const std::string key_prefix =
      std::to_string(std::hash<std::string>{}(lists->filename)) + "_" + version + "_";

  size_t offset = lists->start_offset;
  for (size_t i = 0; i < nlist; i++) {
    BlockCacheInvertedLists::List& l = lists->lists[i];
    l.size = l.capacity = sizes[i];
    l.offset = offset;
    CheckListFits(*lists, i);
    lists->cache_keys[i] = key_prefix + std::to_string(i);
    // A local file is read in whole blocks.
    lists->offset_difference[i] = file_reader != nullptr ? 0 : offset % lists->block_size;
    offset += l.size * lists->one_entry_size;
  }

  // What follows the lists is read next.
  if (file_reader != nullptr) {
    file_reader->Seek(offset);
  } else {
    fseek(file, offset, SEEK_SET);
  }
  return lists;
}

}  // namespace faiss
