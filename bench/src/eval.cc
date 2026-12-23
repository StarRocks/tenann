#include "eval.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace bench {

using tenann::json;

namespace {

double Ratio(double a, int64_t n) { return n ? a / n : 0.0; }

// Scores of quantized indexes are approximate; allow for float rounding only.
bool OutOfOrder(bool lower_is_better, float prev, float cur) {
  const float eps = 1e-5f * std::max(1.0f, std::fabs(prev));
  return lower_is_better ? cur < prev - eps : cur > prev + eps;
}

}  // namespace

void Tally::Hash(uint64_t* h, int64_t id) {
  *h ^= static_cast<uint64_t>(id);
  *h *= 1099511628211ull;
}

json Tally::ToJson(const std::string& p) const {
  json j;
  j[p + "bad_ids"] = bad_ids;
  j[p + "dup_ids"] = dup_ids;
  j[p + "unsorted"] = unsorted;
  j[p + "filter_viol"] = filter_viol;
  j[p + "range_viol"] = range_viol;
  j[p + "ann_hash"] = std::to_string(ann_hash);
  j[p + "range_hash"] = std::to_string(range_hash);
  if (queries) j[p + "recall"] = Ratio(recall_sum, queries);
  if (scored) {
    j[p + "score_bias"] = Ratio(bias_sum, scored);
    j[p + "score_abs"] = Ratio(abs_sum, scored);
  }
  if (range_q) {
    j[p + "range_recall"] = Ratio(range_recall_sum, range_q);
    j[p + "range_prec"] = Ratio(range_prec_sum, range_q);
  }
  return j;
}

void CheckAnn(bool lower_is_better, const int64_t* ids, const float* scores, int k, const Truth& truth,
              const RowOf& row_of, const ExactFn& exact, const tenann::IdFilter* filter, Tally* t) {
  std::unordered_set<int64_t> seen, want(truth.ids.begin(), truth.ids.end());
  int hit = 0, prev = -1;
  for (int i = 0; i < k; i++) {
    const int64_t id = ids[i];
    Tally::Hash(&t->ann_hash, id);
    if (id < 0) continue;
    if (!seen.insert(id).second) t->dup_ids++;
    if (filter && !filter->IsMember(id)) t->filter_viol++;
    auto it = row_of.find(id);
    if (it == row_of.end()) {
      t->bad_ids++;
      continue;
    }
    hit += want.count(id) ? 1 : 0;
    if (scores) {
      if (prev >= 0 && OutOfOrder(lower_is_better, scores[prev], scores[i])) t->unsorted++;
      prev = i;
      if (exact) {
        const double e = exact(it->second);
        if (std::isfinite(e) && std::isfinite(scores[i])) {
          t->bias_sum += scores[i] - e;
          t->abs_sum += std::fabs(scores[i] - e);
          t->scored++;
        }
      }
    }
  }
  if (truth.ids.empty()) return;  // invariants only
  t->queries++;
  t->recall_sum += double(hit) / truth.ids.size();
}

void CheckRange(bool lower_is_better, const std::vector<int64_t>& ids, const std::vector<float>& scores,
                double thr, const std::vector<int64_t>& want, const RowOf& row_of, const ExactFn& exact,
                Tally* t) {
  std::unordered_set<int64_t> seen, wanted(want.begin(), want.end());
  const double eps = 1e-4 * std::max(1.0, std::fabs(thr));
  int64_t found = 0, correct = 0;
  for (size_t i = 0; i < ids.size(); i++) {
    Tally::Hash(&t->range_hash, ids[i]);
    if (!seen.insert(ids[i]).second) t->dup_ids++;
    if (i < scores.size()) {
      if (lower_is_better ? scores[i] > thr + eps : scores[i] < thr - eps) t->range_viol++;
      if (i > 0 && OutOfOrder(lower_is_better, scores[i - 1], scores[i])) t->unsorted++;
    }
    auto it = row_of.find(ids[i]);
    if (it == row_of.end()) {
      t->bad_ids++;
      continue;
    }
    found += wanted.count(ids[i]) ? 1 : 0;
    if (exact) {
      const double e = exact(it->second);
      correct += (lower_is_better ? e <= thr + eps : e >= thr - eps) ? 1 : 0;
    }
  }
  t->range_q++;
  t->range_recall_sum += want.empty() ? 1.0 : double(found) / want.size();
  t->range_prec_sum += ids.empty() ? 1.0 : double(correct) / ids.size();
}

}  // namespace bench
