// One bench case: what to build, how to feed it, and how to search it. Cases arrive as JSON lines
// produced by bench/lib/suites.py; every field has a default so old case files keep working.
#pragma once

#include <cstdint>
#include <string>

#include "tenann/common/json.h"
#include "tenann/store/index_meta.h"

namespace bench {

using tenann::json;

struct Case {
  std::string name;
  std::string index = "hnsw";  // hnsw | ivfpq | ivfsq
  std::string quant = "flat";  // hnsw storage: flat | sq8 | sq4 | pq
  std::string metric = "l2";   // l2 | ip | cos
  std::string backend;         // cos only: l2 | ip; empty = library default
  bool normed = false;         // cos input is unit length and is_vector_normed=true
  int dim = 64;
  int n = 2000;
  std::string data = "gauss";  // see data.h
  // none | ids | ids-null: custom row ids 1000000 + 7 * row, every 5th row null
  // offset-null: StarRocks today -- custom row ids enabled, ids = row offsets, null flags all zero
  // rowid-zero-null: offsets + all-zero null flags with custom row ids not enabled
  std::string ids = "ids-null";
  int flush_rows = 1000;           // SetFlushThresholdRows; 0 disables intermediate flushes
  std::string flushes = "once";    // once | twice (half, Flush, rest, Flush) | empty-first
  int batch = 97;                  // rows per Add
  bool int8 = true;                // hnsw_int8_build
  bool acct = true;                // attach a MemoryAccountant
  uint32_t seed = 1;
  json params = json::object();    // index_params, merged over the defaults
  json search = json::object();    // search_params

  static Case FromJson(const json& j);
  json ToJson() const;

  bool IsCos() const { return metric == "cos"; }
  bool LowerIsBetter() const { return metric == "l2"; }
  bool CustomIds() const { return ids == "ids" || ids == "ids-null" || ids == "offset-null"; }
  bool HasNulls() const { return ids == "ids-null"; }
};

// The row id StarRocks would hand tenann for row i, and whether the row ends up in the index.
int64_t RowId(const Case& c, int64_t i);

// IndexMeta for building and reading the case. `cache` turns on write_index_cache and
// cache_index_file, the way StarRocks does with enable_vector_index_cache_on_build.
tenann::IndexMeta MakeMeta(const Case& c, bool cache);

}  // namespace bench
