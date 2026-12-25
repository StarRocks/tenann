#include "feed.h"

#include <sys/resource.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <vector>

#include "tenann/builder/index_builder.h"
#include "tenann/common/error.h"
#include "tenann/factory/index_factory.h"
#include "tenann/index/index_cache.h"
#if __has_include("tenann/builder/memory_accountant.h")
#include "tenann/builder/memory_accountant.h"
#endif

namespace bench {

using namespace tenann;

namespace {

double Now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double CpuSeconds() {
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return u.ru_utime.tv_sec + u.ru_stime.tv_sec + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) * 1e-6;
}

#ifdef TENANN_HAS_BUILD_MEMORY_ACCOUNTANT
struct CountingAccountant : MemoryAccountant {
  void Charge(int64_t b) override {
    const int64_t now = cur += b;
    int64_t p = peak.load();
    while (now > p && !peak.compare_exchange_weak(p, now)) {
    }
  }
  void Release(int64_t b) override { cur -= b; }
  std::atomic<int64_t> cur{0}, peak{0};
};
#endif

}  // namespace

long StatusKb(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind(key, 0) == 0) return std::stol(line.substr(strlen(key)));
  return 0;
}

void ResetPeakRss() {
  // "5" resets VmHWM to the current RSS (Linux >= 4.0).
  if (FILE* f = fopen("/proc/self/clear_refs", "w")) {
    fputs("5", f);
    fclose(f);
  }
}

BuildStats BuildIndex(const Case& c, const IndexMeta& meta, const float* rows, const uint8_t* nulls,
                      const std::string& path, bool cache) {
  BuildStats st;
#ifdef TENANN_HAS_BUILD_MEMORY_ACCOUNTANT
  auto acct = std::make_shared<CountingAccountant>();
#endif
  std::remove(path.c_str());
  ResetPeakRss();
  const long rss0 = StatusKb("VmRSS:");
  const double t0 = Now(), c0 = CpuSeconds();
  try {
    auto b = IndexFactory::CreateBuilderFromMeta(meta);
    b->SetFlushThresholdRows(c.flush_rows);
#ifdef TENANN_HAS_BUILD_MEMORY_ACCOUNTANT
    if (c.acct) {
      b->SetMemoryAccountant(acct);
      st.acct_used = true;
    }
#endif
    if (c.CustomIds()) b->EnableCustomRowId();
    if (cache) b->index_writer()->SetIndexCache(GetGlobalIndexCache());
    b->Open(path);

    const size_t dim = c.dim, batch = std::max(1, c.batch);
    std::vector<int64_t> ids(batch);
    std::vector<uint8_t> zero(batch, 0);
    auto add = [&](int64_t from, int64_t to) {
      for (int64_t off = from; off < to; off += batch) {
        const size_t m = std::min<int64_t>(batch, to - off);
        ArraySeqView view{.data = reinterpret_cast<uint8_t*>(const_cast<float*>(rows + off * dim)),
                          .dim = static_cast<uint32_t>(dim),
                          .size = static_cast<uint32_t>(m),
                          .elem_type = PrimitiveType::kFloatType};
        for (size_t t = 0; t < m; t++) ids[t] = RowId(c, off + t);
        if (c.ids == "none")
          b->Add({view});
        else if (c.ids == "ids")
          b->Add({view}, ids.data());
        else if (c.ids == "ids-null")
          b->Add({view}, ids.data(), nulls + off);
        else  // offset-null, rowid-zero-null
          b->Add({view}, ids.data(), zero.data());
      }
    };
    const int64_t split = c.flushes == "twice" ? c.n / 2 : c.n;
    if (c.flushes == "empty-first") b->Flush();
    add(0, split);
    if (c.flushes == "twice") b->Flush();
    add(split, c.n);
    b->Flush();
    b->Close();
  } catch (const tenann::Error& e) {  // tenann::Error does not expose std::exception publicly
    st.exc = e.what();
  } catch (const std::exception& e) {
    st.exc = e.what();
  } catch (...) {
    st.exc = "unknown exception";
  }
  st.wall_s = Now() - t0;
  st.cpu_s = CpuSeconds() - c0;
  st.peak_rss_mb = (StatusKb("VmHWM:") - rss0) / 1024.0;
#ifdef TENANN_HAS_BUILD_MEMORY_ACCOUNTANT
  st.acct_final = acct->cur.load();
  st.acct_peak = acct->peak.load();
#endif
  return st;
}

}  // namespace bench
