// The ways StarRocks gets a built index into a searcher. Every path must give the same results.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "tenann/searcher/ann_searcher.h"
#include "tenann/store/index_meta.h"

namespace bench {

enum class ReadPath {
  kFile,        // searcher->ReadIndex(path): tenann reads the file itself
  kSupplied,    // StarRocks' VectorIndexFileReader: an external reader that also supplies the
                // memory faiss deserializes into (AllocateForRead)
  kZeroCopy,    // an external reader holding the whole file, offered via TryGetZeroCopyBuffer
  kBlockCache,  // IVF-PQ with cache_index_block: inverted lists read on demand
  kCache,       // the index the build left in the global cache (write_index_cache)
};

const char* ReadPathName(ReadPath p);

// Paths that apply to an index type, kFile first. kCache is driven separately (needs a cache build).
std::vector<ReadPath> ReadPathsFor(const std::string& index);

std::shared_ptr<tenann::AnnSearcher> OpenSearcher(tenann::IndexMeta meta, const std::string& path,
                                                  ReadPath how);

}  // namespace bench
