// Builds an index through the public builder API the way StarRocks feeds it, and measures the build.
#pragma once

#include <cstdint>
#include <string>

#include "case.h"

namespace bench {

struct BuildStats {
  std::string exc;       // empty when the build succeeded
  double wall_s = 0;
  double cpu_s = 0;      // user + system of the whole process during the build
  double peak_rss_mb = 0;  // VmHWM during the build minus VmRSS before it
  bool acct_used = false;
  int64_t acct_final = 0;  // bytes still charged after Close; must be 0
  int64_t acct_peak = 0;
};

// Feeds rows [0, c.n) in batches of c.batch following c.ids / c.flushes, then Flush + Close.
// `nulls` may be null when the case has no null flags.
BuildStats BuildIndex(const Case& c, const tenann::IndexMeta& meta, const float* rows,
                      const uint8_t* nulls, const std::string& path, bool cache);

// Resident memory helpers (Linux /proc).
long StatusKb(const char* key);
void ResetPeakRss();

}  // namespace bench
