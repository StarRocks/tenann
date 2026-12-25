#include "readers.h"

#include <cstdio>
#include <cstring>
#include <vector>

#include "tenann/factory/ann_searcher_factory.h"
#include "tenann/store/index_file_reader.h"

namespace bench {

using namespace tenann;

namespace {

// Holds the whole file in memory, like a StarRocks reader that fetched it from object storage.
class StagedReader : public IndexFileReader {
 public:
  StagedReader(const std::string& path, bool supply, bool zero_copy)
      : name_(path), supply_(supply), zero_copy_(zero_copy) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    fseek(f, 0, SEEK_END);
    bytes_ = std::make_shared<std::vector<uint8_t>>(ftell(f));
    fseek(f, 0, SEEK_SET);
    const size_t got = fread(bytes_->data(), 1, bytes_->size(), f);
    fclose(f);
    if (got != bytes_->size()) throw std::runtime_error("short read " + path);
  }

  int64_t Read(void* data, int64_t count) override {
    if (count < 0 || pos_ + count > int64_t(bytes_->size())) return -1;
    if (count == 0) return 0;  // faiss asks for 0 bytes with a null destination
    memcpy(data, bytes_->data() + pos_, count);
    pos_ += count;
    return count;
  }
  int64_t ReadAt(int64_t offset, void* data, int64_t count) override {
    if (offset < 0 || count < 0 || offset + count > int64_t(bytes_->size())) return -1;
    if (count == 0) return 0;
    memcpy(data, bytes_->data() + offset, count);
    return count;
  }
  void Seek(int64_t position) override { pos_ = position; }
  int64_t GetSize() override { return bytes_->size(); }
  const std::string& filename() const override { return name_; }

#ifdef BENCH_HAS_ALLOCATE_FOR_READ
  void* AllocateForRead(size_t bytes, std::shared_ptr<MemoryOwner>* owner) override {
    if (!supply_) return nullptr;
    auto* o = new Block(bytes);
    owner->reset(o);
    return o->p;
  }
#endif
#ifdef BENCH_HAS_ZERO_COPY
  ZeroCopyBuffer TryGetZeroCopyBuffer() override {
    if (!zero_copy_) return ZeroCopyBuffer{};
    return ZeroCopyBuffer{bytes_->data(), int64_t(bytes_->size()), bytes_};
  }
#endif

 private:
#ifdef BENCH_HAS_ALLOCATE_FOR_READ
  struct Block : MemoryOwner {
    explicit Block(size_t n) : p(new uint8_t[n]), n(n) {}
    ~Block() override {
      memset(p, 0xDD, n);  // a view left dangling reads garbage instead of stale bytes
      delete[] p;
    }
    uint8_t* p;
    size_t n;
  };
#endif
  std::string name_;
  bool supply_, zero_copy_;
  std::shared_ptr<std::vector<uint8_t>> bytes_;
  int64_t pos_ = 0;
};

}  // namespace

const char* ReadPathName(ReadPath p) {
  switch (p) {
    case ReadPath::kFile: return "file";
    case ReadPath::kSupplied: return "supplied";
    case ReadPath::kZeroCopy: return "zerocopy";
    case ReadPath::kBlockCache: return "blockcache";
    case ReadPath::kCache: return "cache";
  }
  return "?";
}

std::vector<ReadPath> ReadPathsFor(const std::string& index) {
  std::vector<ReadPath> v{ReadPath::kFile};
#ifdef BENCH_HAS_ALLOCATE_FOR_READ
  v.push_back(ReadPath::kSupplied);
#endif
#ifdef BENCH_HAS_ZERO_COPY
  if (index == "hnsw") v.push_back(ReadPath::kZeroCopy);
#endif
  if (index == "ivfpq") v.push_back(ReadPath::kBlockCache);
  return v;
}

std::shared_ptr<AnnSearcher> OpenSearcher(IndexMeta meta, const std::string& path, ReadPath how) {
  meta.index_reader_options()["cache_index_file"] = how == ReadPath::kCache;
  meta.index_reader_options()["cache_index_block"] = how == ReadPath::kBlockCache;
  auto s = AnnSearcherFactory::CreateSearcherFromMeta(meta);
  if (how == ReadPath::kSupplied || how == ReadPath::kZeroCopy)
    s->ReadIndex(std::make_shared<StagedReader>(path, how == ReadPath::kSupplied, how == ReadPath::kZeroCopy));
  else
    s->ReadIndex(path);
  return s;
}

}  // namespace bench
