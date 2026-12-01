// Dataset mode: one index config on a real (or materialized synthetic) dataset, fed the way
// StarRocks feeds it. Prints one JSON line per measurement: build, load, search (per ef/nprobe),
// range (per rank), score.
#pragma once

#include <string>
#include <vector>

#include "case.h"

namespace bench {

struct DatasetOpts {
  std::string data, queries, gt;  // f32 rows, f32 queries, int64 ground truth (nq x gt_k row numbers)
  int64_t n = 0, nq = 0;
  int gt_k = 100;
  std::string path;               // index file to write
  int threads = 4;                // concurrent searchers for the throughput number
  std::vector<int> sweep;         // efSearch for HNSW, nprobe for IVF
  std::vector<int> range_ranks{10, 50};
  std::string label;              // copied into every line
  // build | search | all. bench.py runs build and search in separate processes, so the load and
  // the searches do not inherit the heap the build left behind.
  std::string phase = "all";
  int reps = 3;                   // single-thread passes over the queries per sweep point
};

int RunDataset(const Case& c, const DatasetOpts& o);

}  // namespace bench
