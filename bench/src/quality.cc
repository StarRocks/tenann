#include "quality.h"

#include <sys/stat.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#include "data.h"
#include "eval.h"
#include "feed.h"
#include "probe.h"
#include "readers.h"

namespace bench {

using namespace tenann;

namespace {

constexpr int K = 10;

double Now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void Emit(json j, const std::string& label) {
  j["label"] = label;
  std::printf("%s\n", j.dump().c_str());
  std::fflush(stdout);
}

double Pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, size_t(p * v.size()))];
}

}  // namespace

int RunDataset(const Case& c, const DatasetOpts& o) {
  const int d = c.dim;
  auto rows = ReadF32(o.data, o.n, d);
  auto qs = ReadF32(o.queries, o.nq, d);
  std::vector<int64_t> gt(size_t(o.nq) * o.gt_k);
  {
    FILE* f = fopen(o.gt.c_str(), "rb");
    if (!f || fread(gt.data(), sizeof(int64_t), gt.size(), f) != gt.size())
      throw std::runtime_error("cannot read ground truth " + o.gt);
    fclose(f);
  }
  const auto nulls = MakeNulls(o.n, false);
  const auto meta = MakeMeta(c, false);
  const bool lower = c.LowerIsBetter();
  const std::string metric = c.metric;

  if (o.phase != "search") {
    auto st = BuildIndex(c, meta, rows.data(), nulls.data(), o.path, false);
    struct stat sb;
    const double file_mb = stat(o.path.c_str(), &sb) == 0 ? sb.st_size / 1048576.0 : -1;
    json b{{"kind", "build"}, {"name", c.name}, {"build_exc", st.exc}, {"build_s", st.wall_s},
           {"cpu_s", st.cpu_s}, {"peak_rss_mb", st.peak_rss_mb}, {"file_mb", file_mb}};
    if (st.acct_used) b["acct_peak_mb"] = st.acct_peak / 1048576.0;
    if (st.exc.empty()) b["probe"] = ProbeFile(o.path, {});
    Emit(b, o.label);
    if (!st.exc.empty()) return 1;
    if (o.phase == "build") return 0;
  }

  // Load.
  const long rss0 = StatusKb("VmRSS:");
  double t0 = Now();
  auto s0 = OpenSearcher(meta, o.path, ReadPath::kFile);
  Emit(json{{"kind", "load"}, {"name", c.name}, {"load_s", Now() - t0},
            {"rss_mb", (StatusKb("VmRSS:") - rss0) / 1024.0}},
       o.label);
  std::vector<std::shared_ptr<AnnSearcher>> searchers{s0};
  for (int t = 1; t < o.threads; t++) searchers.push_back(OpenSearcher(meta, o.path, ReadPath::kFile));

  RowOf row_of;
  row_of.reserve(o.n);
  for (int64_t i = 0; i < o.n; i++) row_of[RowId(c, i)] = i;
  auto qview = [&](int64_t qi) {
    return PrimitiveSeqView{.data = reinterpret_cast<uint8_t*>(qs.data() + size_t(qi) * d),
                            .size = uint32_t(d), .elem_type = PrimitiveType::kFloatType};
  };
  auto exact_for = [&](int64_t qi) -> ExactFn {
    return [&, qi](int64_t r) { return ExactScore(metric, qs.data() + size_t(qi) * d, rows.data() + size_t(r) * d, d); };
  };
  const std::string knob = c.index == "hnsw" ? "efSearch" : "nprobe";

  // Recall, latency and throughput per sweep point; scores from the last point.
  Tally last;
  for (int v : o.sweep) {
    for (auto& s : searchers) s->SetSearchParamItem(knob, v);
    Tally t;
    std::vector<double> lat;
    lat.reserve(o.nq * o.reps);
    std::vector<int64_t> ids(K);
    std::vector<float> sc(K);
    for (int rep = 0; rep < o.reps; rep++) {
      for (int64_t qi = 0; qi < o.nq; qi++) {
        std::fill(ids.begin(), ids.end(), -1);
        const double a = Now();
        s0->AnnSearch(qview(qi), K, ids.data(), reinterpret_cast<uint8_t*>(sc.data()));
        lat.push_back((Now() - a) * 1e6);
        if (rep > 0) continue;  // results are the same every pass
        Truth truth;
        truth.ids.assign(gt.begin() + qi * o.gt_k, gt.begin() + qi * o.gt_k + K);
        CheckAnn(lower, ids.data(), sc.data(), K, truth, row_of, exact_for(qi), nullptr, &t);
      }
    }
    std::atomic<int64_t> next{0};
    const int64_t total = o.nq * 3;
    t0 = Now();
    std::vector<std::thread> ts;
    for (int th = 0; th < o.threads; th++)
      ts.emplace_back([&, th] {
        std::vector<int64_t> r(K);
        for (int64_t i; (i = next.fetch_add(1)) < total;) searchers[th]->AnnSearch(qview(i % o.nq), K, r.data());
      });
    for (auto& th : ts) th.join();
    const double qps_n = total / (Now() - t0);
    double sum = 0;
    for (double l : lat) sum += l;
    json j{{"kind", "search"}, {"name", c.name}, {knob, v}, {"sweep", v},
           {"recall10", t.queries ? t.recall_sum / t.queries : 0}, {"qps1", lat.size() / (sum / 1e6)},
           {"qps_threads", qps_n}, {"threads", o.threads}, {"p50_us", Pct(lat, 0.5)}, {"p99_us", Pct(lat, 0.99)},
           {"bad_ids", t.bad_ids}, {"dup_ids", t.dup_ids}, {"unsorted", t.unsorted}};
    Emit(j, o.label);
    last = t;
  }
  if (last.scored)
    Emit(json{{"kind", "score"}, {"name", c.name}, {"sweep", o.sweep.back()},
              {"bias", last.bias_sum / last.scored}, {"abs", last.abs_sum / last.scored}},
         o.label);

  // Range: threshold per query = exact score of its rank-r neighbor; the exact set is the top r.
  for (int r : o.range_ranks) {
    if (r > o.gt_k) continue;
    Tally t;
    const auto order = lower ? AnnSearcher::ResultOrder::kAscending : AnnSearcher::ResultOrder::kDescending;
    for (int64_t qi = 0; qi < o.nq; qi++) {
      const int64_t* g = gt.data() + qi * o.gt_k;
      const double thr = exact_for(qi)(g[r - 1]);
      std::vector<int64_t> want(g, g + r), rid;
      std::vector<float> rsc;
      s0->RangeSearch(qview(qi), float(thr), -1, order, &rid, &rsc);
      CheckRange(lower, rid, rsc, thr, want, row_of, exact_for(qi), &t);
    }
    Emit(json{{"kind", "range"}, {"name", c.name}, {"rank", r}, {"sweep", o.sweep.back()},
              {"recall", t.range_recall_sum / t.range_q}, {"prec", t.range_prec_sum / t.range_q},
              {"range_viol", t.range_viol}, {"bad_ids", t.bad_ids}, {"unsorted", t.unsorted}},
         o.label);
  }
  return 0;
}

}  // namespace bench
