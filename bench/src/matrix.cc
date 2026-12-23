#include "matrix.h"

#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <random>

#include "data.h"
#include "eval.h"
#include "feed.h"
#include "probe.h"
#include "readers.h"
#include "tenann/common/error.h"

namespace bench {

using namespace tenann;

namespace {

constexpr int K = 10;
constexpr size_t kSelfQueries = 30, kNoisyQueries = 20;

// Data on which recall and scores mean something; the rest only has to stay well-formed.
bool QualityData(const std::string& d) {
  return d == "gauss" || d == "clustered" || d == "zerorows" || d == "skewed" || d == "dominant" || d == "tight";
}

// Runs `fn`, records the first exception of `op` into `pj` and reports whether it threw.
template <typename Fn>
bool Try(const char* op, json* pj, Fn&& fn) {
  try {
    fn();
    return true;
  } catch (const tenann::Error& e) {
    if (!pj->contains(std::string(op) + "_exc")) (*pj)[std::string(op) + "_exc"] = std::string(e.what()).substr(0, 200);
  } catch (const std::exception& e) {
    if (!pj->contains(std::string(op) + "_exc")) (*pj)[std::string(op) + "_exc"] = std::string(e.what()).substr(0, 200);
  }
  return false;
}

struct Query {
  std::vector<float> v;
  Truth top, filtered;  // exact top-K, and exact top-K among ids the filter keeps
  double thr = 0;       // range threshold: exact K-th score
  std::vector<int64_t> in_range;
};

}  // namespace

std::string IndexPath(const std::string& dir, const std::string& name) {
  std::string f = name;
  std::replace(f.begin(), f.end(), '/', '_');
  return dir + "/" + f + ".vi";
}

json RunMatrixCase(const Case& c, const MatrixOpts& o) {
  json out;
  out["name"] = c.name;
  auto rows = MakeRows(c.data, c.n, c.dim, c.seed);
  if (c.normed) NormalizeRows(rows.data(), c.n, c.dim);
  const auto nulls = MakeNulls(c.n, c.HasNulls());
  const float* x = rows.data();
  auto row = [&](int64_t i) { return x + size_t(i) * c.dim; };

  std::vector<int64_t> live, want_ids, finite;
  RowOf row_of;
  for (int64_t i = 0; i < c.n; i++) {
    if (c.HasNulls() && nulls[i]) continue;
    live.push_back(i);
    want_ids.push_back(RowId(c, i));
    row_of[RowId(c, i)] = i;
    if (RowFinite(row(i), c.dim)) finite.push_back(i);
  }
  out["want_ntotal"] = live.size();

  const auto meta = MakeMeta(c, o.cache);
  const std::string path = IndexPath(o.dir, c.name);
  if (o.build) {
    auto st = BuildIndex(c, meta, x, nulls.data(), path, o.cache);
    out["build_exc"] = st.exc;
    if (st.acct_used) {
      out["acct_final"] = st.acct_final;
      out["acct_peak"] = st.acct_peak;
    }
    if (!st.exc.empty()) {
      std::remove(path.c_str());
      return out;
    }
  } else {
    struct stat sb;
    if (stat(path.c_str(), &sb) != 0) {
      out["missing"] = true;
      return out;
    }
  }
  out["probe"] = ProbeFile(path, want_ids);
  out["md5"] = Md5(path);

  // Self queries: finite live rows must find themselves.
  std::vector<int64_t> self;
  for (size_t t = 0; t < finite.size() && self.size() < kSelfQueries;
       t += std::max<size_t>(1, finite.size() / kSelfQueries))
    self.push_back(finite[t]);

  // Noisy copies of the self rows with their exact answers.
  const bool quality = QualityData(c.data) && finite.size() >= 50;
  const bool lower = c.LowerIsBetter();
  const std::string metric = c.metric;
  EvenIdFilter filter;
  std::vector<Query> queries;
  std::mt19937 rng(c.seed + 77);
  std::normal_distribution<float> g(0.0f, 1.0f);
  for (size_t t = 0; t < self.size() && queries.size() < kNoisyQueries; t++) {
    Query q;
    const float* r = row(self[t]);
    q.v.assign(r, r + c.dim);
    for (auto& v : q.v) v += 0.05f * g(rng) * std::max(std::fabs(v), 0.1f);
    if (quality) {
      std::vector<std::pair<double, int64_t>> ex;
      for (int64_t i : finite) ex.push_back({ExactScore(metric, q.v.data(), row(i), c.dim), i});
      std::sort(ex.begin(), ex.end(), [&](auto& a, auto& b) { return Better(lower, a.first, b.first); });
      for (auto& [s, i] : ex) {
        const int64_t id = RowId(c, i);
        if (q.top.ids.size() < K) q.top.ids.push_back(id), q.top.scores.push_back(s);
        if (q.filtered.ids.size() < K && filter.IsMember(id)) q.filtered.ids.push_back(id), q.filtered.scores.push_back(s);
      }
      if (ex.size() >= K) {
        q.thr = ex[K - 1].first;
        for (auto& [s, i] : ex)
          if (!Better(lower, q.thr, s)) q.in_range.push_back(RowId(c, i));
      }
    }
    queries.push_back(std::move(q));
  }

  auto paths = o.cache ? std::vector<ReadPath>{ReadPath::kCache} : ReadPathsFor(c.index);
  std::string first_hash;
  json mismatch = json::array();
  for (ReadPath how : paths) {
    std::fprintf(stderr, "PATH %s\n", ReadPathName(how));  // lets bench.py attribute sanitizer reports
    json pj;
    Tally t, tf;  // tf: filtered searches
    int self_hits = 0;
    std::shared_ptr<AnnSearcher> s;
    if (Try("read", &pj, [&] { s = OpenSearcher(meta, path, how); })) {
      for (int64_t i : self) {
        int64_t got = -1;
        PrimitiveSeqView qv{.data = reinterpret_cast<uint8_t*>(const_cast<float*>(row(i))),
                            .size = uint32_t(c.dim), .elem_type = PrimitiveType::kFloatType};
        if (Try("ann", &pj, [&] { s->AnnSearch(qv, 1, &got); })) {
          Tally::Hash(&t.ann_hash, got);
          self_hits += got == RowId(c, i);
        }
      }
      for (auto& q : queries) {
        PrimitiveSeqView qv{.data = reinterpret_cast<uint8_t*>(q.v.data()), .size = uint32_t(c.dim),
                            .elem_type = PrimitiveType::kFloatType};
        ExactFn exact;
        if (quality) exact = [&](int64_t r) { return ExactScore(metric, q.v.data(), row(r), c.dim); };
        std::vector<int64_t> ids(K, -1);
        std::vector<float> sc(K, 0);
        if (Try("ann", &pj, [&] { s->AnnSearch(qv, K, ids.data(), reinterpret_cast<uint8_t*>(sc.data())); }))
          CheckAnn(lower, ids.data(), sc.data(), K, q.top, row_of, exact, nullptr, &t);
        if (!quality) continue;
        std::fill(ids.begin(), ids.end(), -1);
        if (Try("filter", &pj, [&] {
              s->AnnSearch(qv, K, ids.data(), reinterpret_cast<uint8_t*>(sc.data()), &filter);
            }))
          CheckAnn(lower, ids.data(), sc.data(), K, q.filtered, row_of, exact, &filter, &tf);
        if (q.in_range.empty()) continue;
        std::vector<int64_t> rids;
        std::vector<float> rsc;
        const auto order = lower ? AnnSearcher::ResultOrder::kAscending : AnnSearcher::ResultOrder::kDescending;
        if (Try("range", &pj, [&] { s->RangeSearch(qv, float(q.thr), -1, order, &rids, &rsc); }))
          CheckRange(lower, rids, rsc, q.thr, q.in_range, row_of, exact, &t);
      }
    }
    pj.update(t.ToJson());
    pj.update(tf.ToJson("f_"));
    pj["self_hits"] = self_hits;
    pj["self_asked"] = self.size();
    const std::string h = pj["ann_hash"].get<std::string>() + pj["range_hash"].get<std::string>() +
                          pj["f_ann_hash"].get<std::string>();
    if (first_hash.empty()) first_hash = h;
    else if (h != first_hash) mismatch.push_back(ReadPathName(how));
    out["paths"][ReadPathName(how)] = pj;
  }
  out["readpath_mismatch"] = mismatch;
  out["quality"] = quality;
  if (!o.keep) std::remove(path.c_str());
  return out;
}

}  // namespace bench
