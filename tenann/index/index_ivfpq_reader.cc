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

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "faiss/Index.h"
#include "faiss/IndexIVFPQR.h"
#include "faiss/IndexIVFRaBitQ.h"
#include "faiss/IndexPreTransform.h"
#include "faiss/MetaIndexes.h"
#include "faiss/impl/FaissAssert.h"
#include "faiss/impl/FaissException.h"
#include "faiss/impl/io.h"
#include "faiss/impl/io_macros.h"
#include "faiss/index_io.h"
#include "faiss/invlists/InvertedListsIOHook.h"
#include "faiss/utils/hamming.h"
#include "tenann/common/logging.h"
#include "tenann/index/faiss_io_reader_adapter.h"
#include "tenann/index/internal/index_ivfpq.h"
#include "tenann/util/defer.h"
#include "tenann/util/stop_watch.h"

namespace faiss {

using faiss::idx_t;

/*************************************************************
 * Copied from faiss/impl/index_read.cpp
 **************************************************************/

static void read_index_header(Index* idx, IOReader* f) {
  READ1(idx->d);
  READ1(idx->ntotal);
  idx_t dummy;
  READ1(dummy);
  READ1(dummy);
  READ1(idx->is_trained);
  READ1(idx->metric_type);
  if (idx->metric_type > 1) {
    READ1(idx->metric_arg);
  }
  idx->verbose = false;
}

static void read_direct_map(DirectMap* dm, IOReader* f) {
  char maintain_direct_map;
  READ1(maintain_direct_map);
  dm->type = (DirectMap::Type)maintain_direct_map;
  READVECTOR(dm->array);
  if (dm->type == DirectMap::Hashtable) {
    using faiss::idx_t;
    std::vector<std::pair<idx_t, idx_t>> v;
    READVECTOR(v);
    std::unordered_map<idx_t, idx_t>& map = dm->hashtable;
    map.reserve(v.size());
    for (auto it : v) {
      map[it.first] = it.second;
    }
  }
}

static void read_ivf_header(IndexIVF* ivf, IOReader* f,
                            std::vector<std::vector<idx_t>>* ids = nullptr) {
  read_index_header(ivf, f);
  READ1(ivf->nlist);
  READ1(ivf->nprobe);
  ivf->quantizer = read_index(f);
  ivf->own_fields = true;
  if (ids) {  // used in legacy "Iv" formats
    ids->resize(ivf->nlist);
    for (size_t i = 0; i < ivf->nlist; i++) READVECTOR((*ids)[i]);
  }
  read_direct_map(&ivf->direct_map, f);
}

// used for legacy formats
static ArrayInvertedLists* set_array_invlist(IndexIVF* ivf, std::vector<std::vector<idx_t>>& ids) {
  ArrayInvertedLists* ail = new ArrayInvertedLists(ivf->nlist, ivf->code_size);
  // Copy ids since MaybeOwnedVector doesn't support swap with vector
  for (size_t i = 0; i < ids.size(); i++) {
    ail->ids[i].resize(ids[i].size());
    std::copy(ids[i].begin(), ids[i].end(), ail->ids[i].data());
  }
  ivf->invlists = ail;
  ivf->own_invlists = true;
  return ail;
}

static void read_ArrayInvertedLists_sizes(IOReader* f, std::vector<size_t>& sizes) {
  uint32_t list_type;
  READ1(list_type);
  if (list_type == fourcc("full")) {
    size_t os = sizes.size();
    READVECTOR(sizes);
    FAISS_THROW_IF_NOT(os == sizes.size());
  } else if (list_type == fourcc("sprs")) {
    std::vector<size_t> idsizes;
    READVECTOR(idsizes);
    FAISS_THROW_IF_NOT(idsizes.size() % 2 == 0);
    for (size_t j = 0; j < idsizes.size(); j += 2) {
      FAISS_THROW_IF_NOT(idsizes[j] < sizes.size());
      sizes[idsizes[j]] = idsizes[j + 1];
    }
  } else {
    FAISS_THROW_FMT("list_type %ud (\"%s\") not recognized", list_type,
                    fourcc_inv_printable(list_type).c_str());
  }
}

InvertedLists* read_InvertedLists_with_block_cache(
    IOReader* f, int io_flags, tenann::IndexCache* index_cache,
    tenann::IndexFileReaderPtr file_reader = nullptr) {
  uint32_t h;
  READ1(h);
  if (h == fourcc("il00")) {
    fprintf(stderr,
            "read_InvertedLists:"
            " WARN! inverted lists not stored with IVF object\n");
    return nullptr;
  } else if (h == fourcc("ilar")) {
    size_t nlist, code_size;
    READ1(nlist);
    READ1(code_size);
    std::vector<size_t> sizes(nlist);
    read_ArrayInvertedLists_sizes(f, sizes);
    auto bc = std::make_shared<BlockCacheInvertedListsIOHook>(index_cache);
    if (file_reader) {
      return bc->read_ArrayInvertedLists(f, io_flags, nlist, code_size, sizes,
                                         std::move(file_reader));
    } else {
      return bc->read_ArrayInvertedLists(f, io_flags, nlist, code_size, sizes);
    }
  } else {
    return InvertedListsIOHook::lookup(h)->read(f, io_flags);
  }
}

static void read_InvertedLists(IndexIVF* ivf, IOReader* f, int io_flags, bool cache_index_block,
                               tenann::IndexCache* index_cache,
                               tenann::IndexFileReaderPtr file_reader = nullptr) {
  InvertedLists* ils = nullptr;
  if (cache_index_block) {
    ils = read_InvertedLists_with_block_cache(f, io_flags, index_cache, std::move(file_reader));
  } else {
    ils = read_InvertedLists(f, io_flags);
  }
  if (ils) {
    FAISS_THROW_IF_NOT(ils->nlist == ivf->nlist);
    FAISS_THROW_IF_NOT(ils->code_size == InvertedLists::INVALID_CODE_SIZE ||
                       ils->code_size == ivf->code_size);
  }
  ivf->invlists = ils;
  ivf->own_invlists = true;
}

static void read_ProductQuantizer(ProductQuantizer* pq, IOReader* f) {
  READ1(pq->d);
  READ1(pq->M);
  READ1(pq->nbits);
  pq->set_derived_values();
  READVECTOR(pq->centroids);
}

/*************************************************************
 * Ported from faiss/impl/index_read.cpp
 **************************************************************/

static void read_ivfpq(IndexIVFPQ* ivpq, IOReader* f, uint32_t h, int io_flags,
                       bool cache_index_block, tenann::IndexCache* index_cache,
                       tenann::IndexFileReaderPtr file_reader = nullptr,
                       int64_t* precompute_table_ns = nullptr) {
  bool legacy = h == fourcc("IvQR") || h == fourcc("IvPQ");

  std::vector<std::vector<idx_t>> ids;
  read_ivf_header(ivpq, f, legacy ? &ids : nullptr);
  READ1(ivpq->by_residual);
  READ1(ivpq->code_size);
  read_ProductQuantizer(&ivpq->pq, f);

  if (legacy) {
    ArrayInvertedLists* ail = set_array_invlist(ivpq, ids);
    for (size_t i = 0; i < ail->nlist; i++) READVECTOR(ail->codes[i]);
  } else {
    read_InvertedLists(ivpq, f, io_flags, cache_index_block, index_cache, std::move(file_reader));
  }

  if (ivpq->is_trained) {
    // precomputed table not stored. It is cheaper to recompute it.
    // precompute_table() may be disabled with a flag.
    ivpq->use_precomputed_table = 0;
    if (ivpq->by_residual) {
      if ((io_flags & IO_FLAG_SKIP_PRECOMPUTE_TABLE) == 0) {
        tenann::MonotonicStopWatch sw;
        sw.start();
        ivpq->precompute_table();
        sw.stop();
        if (precompute_table_ns) {
          *precompute_table_ns = sw.elapsed_time();
        }
      }
    }
  }
}

Index* read_ivf_rabitq_with_block_cache(IOReader* f, tenann::IndexCache* index_cache,
                                        tenann::IndexFileReaderPtr file_reader) {
  // The transform chain: an IVF-RaBitQ index always has its rotation in one.
  uint32_t h;
  READ1(h);
  FAISS_THROW_IF_NOT_FMT(h == fourcc("IxPT"),
                         "an IVF-RaBitQ index starts with its transform chain (IxPT), got %s",
                         fourcc_inv_printable(h).c_str());
  auto index_pt = std::make_unique<IndexPreTransform>();
  index_pt->own_fields = true;
  read_index_header(index_pt.get(), f);
  int nt;
  READ1(nt);
  FAISS_THROW_IF_NOT_FMT(nt >= 1, "invalid transform chain length %d", nt);
  for (int i = 0; i < nt; i++) {
    index_pt->chain.push_back(read_VectorTransform(f));
  }

  // The IndexIVFRaBitQ, read as faiss reads it, except for its inverted lists.
  READ1(h);
  FAISS_THROW_IF_NOT_FMT(h == fourcc("Iwrq") || h == fourcc("Iwrr"),
                         "expected an IndexIVFRaBitQ (Iwrq or Iwrr), got %s",
                         fourcc_inv_printable(h).c_str());
  auto ivrq = std::make_unique<IndexIVFRaBitQ>();
  read_ivf_header(ivrq.get(), f);
  READ1(ivrq->rabitq.d);
  READ1(ivrq->rabitq.code_size);
  int metric_type;
  READ1(metric_type);
  ivrq->rabitq.metric_type = static_cast<MetricType>(metric_type);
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
  read_InvertedLists(ivrq.get(), f, IO_FLAG_READ_ONLY, /*cache_index_block=*/true, index_cache,
                     std::move(file_reader));
  index_pt->index = ivrq.release();
  return index_pt.release();
}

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

BlockCacheInvertedLists::BlockCacheInvertedLists(tenann::IndexCache* index_cache)
    : BlockCacheInvertedLists(0, 0, "", index_cache) {}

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

BlockCacheInvertedListsIOHook::BlockCacheInvertedListsIOHook(tenann::IndexCache* index_cache)
    : InvertedListsIOHook("ilbc", typeid(BlockCacheInvertedLists).name()),
      index_cache(index_cache) {}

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

// Original local-file version
InvertedLists* BlockCacheInvertedListsIOHook::read_ArrayInvertedLists(
    IOReader* f, int /* io_flags */, size_t nlist, size_t code_size,
    const std::vector<size_t>& sizes) const {
  auto ails =
      std::make_unique<BlockCacheInvertedLists>(nlist, code_size, f->name.c_str(), index_cache);
  ails->read_only = true;

  FileIOReader* reader = dynamic_cast<FileIOReader*>(f);
  FAISS_THROW_IF_NOT_MSG(reader, "only supported for File objects");
  FILE* fdesc = reader->f;
  ails->start_offset = ftell(fdesc);
  size_t o = ails->start_offset;

  ails->fd = open(f->name.c_str(), O_RDONLY | O_DIRECT);
  FAISS_THROW_IF_NOT_FMT(ails->fd != -1, "could not open file %s with O_DIRECT: %s",
                         reader->name.c_str(), strerror(errno));

  struct stat buf;
  int ret = fstat(fileno(fdesc), &buf);
  FAISS_THROW_IF_NOT_FMT(ret == 0, "fstat failed: %s", strerror(errno));
  ails->totsize = buf.st_size;
  FAISS_THROW_IF_NOT(o <= ails->totsize);

  // generate cache_keys
  // cache_key = hash(filename) + fileModificationTime + blockId
  std::string prefix = std::to_string(std::hash<std::string>{}(ails->filename)) + "_" +
                       std::to_string(buf.st_mtime) + "_";
  for (size_t i = 0; i < nlist; i++) {
    ails->cache_keys[i] = prefix + std::to_string(i);
  }

  ails->one_entry_size = sizeof(idx_t) + ails->code_size;
  for (size_t i = 0; i < ails->nlist; i++) {
    BlockCacheInvertedLists::List& l = ails->lists[i];
    l.size = l.capacity = sizes[i];
    l.offset = o;
    CheckListFits(*ails, i);
    o += l.size * ails->one_entry_size;

    size_t aligned_offset = (l.offset / ails->block_size) * ails->block_size;
    ails->offset_difference[i] = l.offset - aligned_offset;
  }
  // resume normal reading of file
  fseek(fdesc, o, SEEK_SET);

  return ails.release();
}

// Remote file system version: uses IndexFileReader instead of POSIX fd
InvertedLists* BlockCacheInvertedListsIOHook::read_ArrayInvertedLists(
    IOReader* f, int /* io_flags */, size_t nlist, size_t code_size,
    const std::vector<size_t>& sizes, tenann::IndexFileReaderPtr file_reader) const {
  auto ails =
      std::make_unique<BlockCacheInvertedLists>(nlist, code_size, f->name.c_str(), index_cache);
  ails->read_only = true;
  ails->file_reader = file_reader;
  // fd stays -1; all reads go through file_reader

  ails->totsize = file_reader->GetSize();

  // Use FaissIOReaderAdapter::bytes_read() to determine the start offset of
  // inverted list data. The IOReader has consumed the file header sequentially,
  // so bytes_read() tells us exactly where inverted lists data starts.
  tenann::FaissIOReaderAdapter* faiss_reader = dynamic_cast<tenann::FaissIOReaderAdapter*>(f);
  ails->start_offset = faiss_reader ? faiss_reader->bytes_read() : 0;
  size_t o = ails->start_offset;

  // For remote FS, use hash(filename) + file_size as cache key (no mtime available).
  std::string prefix = std::to_string(std::hash<std::string>{}(ails->filename)) + "_" +
                       std::to_string(ails->totsize) + "_";
  for (size_t i = 0; i < nlist; i++) {
    ails->cache_keys[i] = prefix + std::to_string(i);
  }

  ails->one_entry_size = sizeof(idx_t) + ails->code_size;
  for (size_t i = 0; i < ails->nlist; i++) {
    BlockCacheInvertedLists::List& l = ails->lists[i];
    l.size = l.capacity = sizes[i];
    l.offset = o;
    CheckListFits(*ails, i);
    o += l.size * ails->one_entry_size;

    // No block alignment needed for remote FS reads
    ails->offset_difference[i] = 0;
  }

  // Advance file_reader past inverted lists data so the caller can
  // continue reading trailing fields (range_search_confidence, etc.).
  file_reader->Seek(o);

  return ails.release();
}

}  // namespace faiss

namespace tenann {
using faiss::fourcc;
using faiss::fourcc_inv_printable;

// TODO: ignore this flag and use IndexCache
static constexpr const int IO_FLAG = faiss::IO_FLAG_READ_ONLY;

IndexIvfPqReader::~IndexIvfPqReader() = default;

IndexRef IndexIvfPqReader::ReadIndexFile(const std::string& path) {
  if (file_reader_) {
    // ---- Remote file system path: use FaissIOReaderAdapter ----
    return ReadIndexFileFromReader(path);
  }

  // ---- Local file system path: original fopen logic ----
  MonotonicStopWatch total_sw;
  total_sw.start();

  auto file = fopen(path.c_str(), "rb");
  Defer defer([file]() {
    if (file != nullptr) fclose(file);
  });

  T_LOG_IF(ERROR, file == nullptr)
      << "could not open [" << path << "] for reading: " << strerror(errno);

  try {
    // init an IOReader for index reading
    faiss::FileIOReader reader(file);
    reader.name = path;

    // the name `f` is needed for faiss IO macros
    auto* f = &reader;

    int64_t precompute_ns = 0;

    // read header
    uint32_t h;
    READ1(h);
    T_LOG_IF(WARNING, h != fourcc("IwPQ") && h != fourcc("IxPT"))
        << "tenann could not read ivfpq from file " << path << ": "
        << "expect magic number `IwPQ` and `IxPT` but got." << fourcc_inv_printable(h);
    if (h == fourcc("IwPQ")) {
      auto index_ivfpq = std::make_unique<IndexIvfPq>();
      // read faiss IndexIVFPQ
      VLOG(VERBOSE_DEBUG) << "cache_index_block: " << index_reader_options_.cache_index_block;
      faiss::read_ivfpq(index_ivfpq.get(), f, h, IO_FLAG, index_reader_options_.cache_index_block,
                        index_cache(), nullptr, &precompute_ns);
      /* read custom fields */
      // read range_search_confidence
      READ1(index_ivfpq->range_search_confidence);
      // read reconstruction_errors
      size_t num_invlists;
      READ1(num_invlists);
      index_ivfpq->reconstruction_errors.resize(num_invlists);
      for (size_t i = 0; i < num_invlists; i++) {
        READVECTOR(index_ivfpq->reconstruction_errors[i]);
      }

      total_sw.stop();
      {
        const int64_t total_ns = static_cast<int64_t>(total_sw.elapsed_time());
        read_timing_stats_.init_index_ns += precompute_ns;
        read_timing_stats_.read_file_ns += std::max<int64_t>(0, total_ns - precompute_ns);
      }

      return std::make_shared<Index>(index_ivfpq.release(),   //
                                     IndexType::kFaissIvfPq,  //
                                     [](void* index) { delete static_cast<faiss::Index*>(index); });
    } else if (h == fourcc("IxPT")) {
      auto index_pt = std::make_unique<faiss::IndexPreTransform>();
      index_pt->own_fields = true;
      faiss::read_index_header(index_pt.get(), f);
      int nt;
      READ1(nt);
      for (int i = 0; i < nt; i++) {
        index_pt->chain.push_back(read_VectorTransform(f));
      }
      auto index_ivfpq = std::make_unique<IndexIvfPq>();
      READ1(h);
      VLOG(VERBOSE_DEBUG) << "cache_index_block: " << index_reader_options_.cache_index_block;
      faiss::read_ivfpq(index_ivfpq.get(), f, h, IO_FLAG, index_reader_options_.cache_index_block,
                        index_cache(), nullptr, &precompute_ns);
      /* read custom fields */
      // read range_search_confidence
      READ1(index_ivfpq->range_search_confidence);
      // read reconstruction_errors
      size_t num_invlists;
      READ1(num_invlists);
      index_ivfpq->reconstruction_errors.resize(num_invlists);
      for (size_t i = 0; i < num_invlists; i++) {
        READVECTOR(index_ivfpq->reconstruction_errors[i]);
      }
      index_pt->index = index_ivfpq.release();

      total_sw.stop();
      {
        const int64_t total_ns = static_cast<int64_t>(total_sw.elapsed_time());
        read_timing_stats_.init_index_ns += precompute_ns;
        read_timing_stats_.read_file_ns += std::max<int64_t>(0, total_ns - precompute_ns);
      }

      return std::make_shared<Index>(
          index_pt.release(),      //
          IndexType::kFaissIvfPq,  //
          [](void* index) { delete static_cast<faiss::IndexPreTransform*>(index); });
    } else {
      T_LOG(INFO) << "Unknow index to tenann::reader. using faiss::reader";

      total_sw.stop();
      read_timing_stats_.read_file_ns += static_cast<int64_t>(total_sw.elapsed_time());

      return std::make_shared<Index>(faiss::read_index(f, IO_FLAG),  //
                                     IndexType::kFaissIvfPq,         //
                                     [](void* index) { delete static_cast<faiss::Index*>(index); });
    }
  } catch (faiss::FaissException& e) {
    T_LOG(ERROR) << e.what();
    return nullptr;
  }
  return nullptr;  // Should not reach here
}

IndexRef IndexIvfPqReader::ReadIndexFileFromReader(const std::string& path) {
  MonotonicStopWatch total_sw;
  total_sw.start();

  try {
    FaissIOReaderAdapter reader(file_reader_);
    auto* f = &reader;

    int64_t precompute_ns = 0;

    uint32_t h;
    READ1(h);
    T_LOG_IF(WARNING, h != fourcc("IwPQ") && h != fourcc("IxPT"))
        << "tenann could not read ivfpq from file " << path << ": "
        << "expect magic number `IwPQ` and `IxPT` but got." << fourcc_inv_printable(h);
    if (h == fourcc("IwPQ")) {
      auto index_ivfpq = std::make_unique<IndexIvfPq>();
      VLOG(VERBOSE_DEBUG) << "cache_index_block: " << index_reader_options_.cache_index_block;
      faiss::read_ivfpq(index_ivfpq.get(), f, h, IO_FLAG, index_reader_options_.cache_index_block,
                        index_cache(), file_reader_, &precompute_ns);
      READ1(index_ivfpq->range_search_confidence);
      size_t num_invlists;
      READ1(num_invlists);
      index_ivfpq->reconstruction_errors.resize(num_invlists);
      for (size_t i = 0; i < num_invlists; i++) {
        READVECTOR(index_ivfpq->reconstruction_errors[i]);
      }

      total_sw.stop();
      {
        // I/O time from adapter captures actual remote read time.
        // Subtract in signed int64_t and clamp at 0: per-call stopwatch overhead
        // can push io_time_ns slightly above total_sw.elapsed_time().
        const int64_t total_ns = static_cast<int64_t>(total_sw.elapsed_time());
        const int64_t io_ns = static_cast<int64_t>(reader.io_time_ns());
        read_timing_stats_.read_file_ns += io_ns;
        read_timing_stats_.init_index_ns += std::max<int64_t>(0, total_ns - io_ns);
      }

      return std::make_shared<Index>(index_ivfpq.release(),   //
                                     IndexType::kFaissIvfPq,  //
                                     [](void* index) { delete static_cast<faiss::Index*>(index); });
    } else if (h == fourcc("IxPT")) {
      auto index_pt = std::make_unique<faiss::IndexPreTransform>();
      index_pt->own_fields = true;
      faiss::read_index_header(index_pt.get(), f);
      int nt;
      READ1(nt);
      for (int i = 0; i < nt; i++) {
        index_pt->chain.push_back(read_VectorTransform(f));
      }
      auto index_ivfpq = std::make_unique<IndexIvfPq>();
      READ1(h);
      VLOG(VERBOSE_DEBUG) << "cache_index_block: " << index_reader_options_.cache_index_block;
      faiss::read_ivfpq(index_ivfpq.get(), f, h, IO_FLAG, index_reader_options_.cache_index_block,
                        index_cache(), file_reader_, &precompute_ns);
      READ1(index_ivfpq->range_search_confidence);
      size_t num_invlists;
      READ1(num_invlists);
      index_ivfpq->reconstruction_errors.resize(num_invlists);
      for (size_t i = 0; i < num_invlists; i++) {
        READVECTOR(index_ivfpq->reconstruction_errors[i]);
      }
      index_pt->index = index_ivfpq.release();

      total_sw.stop();
      {
        const int64_t total_ns = static_cast<int64_t>(total_sw.elapsed_time());
        const int64_t io_ns = static_cast<int64_t>(reader.io_time_ns());
        read_timing_stats_.read_file_ns += io_ns;
        read_timing_stats_.init_index_ns += std::max<int64_t>(0, total_ns - io_ns);
      }

      return std::make_shared<Index>(
          index_pt.release(),      //
          IndexType::kFaissIvfPq,  //
          [](void* index) { delete static_cast<faiss::IndexPreTransform*>(index); });
    } else {
      T_LOG(INFO) << "Unknow index to tenann::reader. using faiss::reader";

      total_sw.stop();
      {
        const int64_t total_ns = static_cast<int64_t>(total_sw.elapsed_time());
        const int64_t io_ns = static_cast<int64_t>(reader.io_time_ns());
        read_timing_stats_.read_file_ns += io_ns;
        read_timing_stats_.init_index_ns += std::max<int64_t>(0, total_ns - io_ns);
      }

      return std::make_shared<Index>(faiss::read_index(f, IO_FLAG),  //
                                     IndexType::kFaissIvfPq,         //
                                     [](void* index) { delete static_cast<faiss::Index*>(index); });
    }
  } catch (faiss::FaissException& e) {
    T_LOG(ERROR) << e.what();
    return nullptr;
  }
  return nullptr;
}

}  // namespace tenann
