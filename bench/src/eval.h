// Checks one search result against the exact answer and accumulates invariants and quality.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "tenann/common/json.h"
#include "tenann/searcher/id_filter.h"

namespace bench {

// The filter StarRocks passes is its own IdFilter subclass (deleted rows); this one keeps even ids.
class EvenIdFilter : public tenann::IdFilter {
 public:
  bool IsMember(tenann::idx_t id) const override { return id % 2 == 0; }
};

// Exact answer of one query: ids best first and their logical scores.
struct Truth {
  std::vector<int64_t> ids;
  std::vector<double> scores;
};

struct Tally {
  // invariants, must stay 0
  int64_t bad_ids = 0;      // id not among the live rows (includes null rows)
  int64_t dup_ids = 0;      // same id twice in one result
  int64_t unsorted = 0;     // scores out of order
  int64_t filter_viol = 0;  // id rejected by the IdFilter
  int64_t range_viol = 0;   // range result beyond the threshold
  // quality
  int64_t queries = 0;
  double recall_sum = 0;
  int64_t scored = 0;
  double bias_sum = 0, abs_sum = 0;  // returned score - exact score
  int64_t range_q = 0;
  double range_recall_sum = 0, range_prec_sum = 0;
  // FNV over returned ids, to compare read paths and versions. Range results are hashed apart:
  // a reader that changes score conversion legitimately changes them, but not the k-NN ids.
  uint64_t ann_hash = 1469598103934665603ull, range_hash = 1469598103934665603ull;

  static void Hash(uint64_t* h, int64_t id);
  tenann::json ToJson(const std::string& prefix = "") const;
};

// Maps returned ids back to rows; ids missing from the map are bad ids.
using RowOf = std::unordered_map<int64_t, int64_t>;
// Exact logical score of a row for the current query.
using ExactFn = std::function<double(int64_t row)>;

// k-NN result: ids (-1 = padding) with their returned scores (may be null).
void CheckAnn(bool lower_is_better, const int64_t* ids, const float* scores, int k, const Truth& truth,
              const RowOf& row_of, const ExactFn& exact, const tenann::IdFilter* filter, Tally* t);

// Range result for threshold `thr` (distance upper bound for l2, score lower bound otherwise).
// `want` is the exact result set.
void CheckRange(bool lower_is_better, const std::vector<int64_t>& ids, const std::vector<float>& scores,
                double thr, const std::vector<int64_t>& want, const RowOf& row_of, const ExactFn& exact,
                Tally* t);

}  // namespace bench
