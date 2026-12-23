// tenann_bench: the driver bench/bench.py runs against each tenann build. Same source for every
// version under test; optional tenann features are switched on by -DBENCH_HAS_* from bench.py.
//
//   tenann_bench version
//   tenann_bench matrix  --cases <jsonl> --dir <dir> [--read-only] [--keep] [--cache]
//                        [--omp N] [--progress <file>] [--concurrent T]
//   tenann_bench dataset --case <json> --data <f32> --queries <f32> --gt <bin> --n N --nq Q
//                        --path <vi> [--gt-k 100] [--sweep 40,100,200] [--threads 4] [--omp N] [--label L]
//                        [--phase build|search|all] [--reps 3]
//   tenann_bench gt      --data <f32> --queries <f32> --n N --nq Q --dim D --metric l2|ip|cos --k K --out <bin>
//   tenann_bench gen     --kind skewed|tight|... --n N --dim D --seed S --out <f32>
#include <fcntl.h>
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

#include "case.h"
#include "data.h"
#include "matrix.h"
#include "quality.h"
#include "tenann/common/error.h"
#include "tenann/index/default_index_cache.h"
#include "tenann/index/index_cache.h"
#include "tenann/version.h"
#if __has_include("tenann/common/simd_info.h")
#include "tenann/common/simd_info.h"
#define BENCH_HAS_SIMD_INFO 1
#endif

using namespace bench;

namespace {

std::map<std::string, std::string> g_flags;

std::string Flag(const std::string& k, const std::string& d = "") {
  auto it = g_flags.find(k);
  return it == g_flags.end() ? d : it->second;
}
bool Has(const std::string& k) { return g_flags.count(k) > 0; }

std::vector<int> Ints(const std::string& s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');)
    if (!t.empty()) v.push_back(std::stoi(t));
  return v;
}

std::vector<Case> ReadCases(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<Case> cases;
  for (std::string line; std::getline(f, line);)
    if (!line.empty()) cases.push_back(Case::FromJson(json::parse(line)));
  return cases;
}

int Version() {
  json j{{"tenann_version", tenann::TENANN_VERSION}};
#ifdef BENCH_HAS_SIMD_INFO
  j["simd"] = tenann::SimdLevelName();
#endif
  json f = json::array();
#ifdef BENCH_HAS_ALLOCATE_FOR_READ
  f.push_back("allocate_for_read");
#endif
#ifdef BENCH_HAS_ZERO_COPY
  f.push_back("zero_copy");
#endif
#ifdef TENANN_HAS_BUILD_MEMORY_ACCOUNTANT
  f.push_back("memory_accountant");
#endif
  j["features"] = f;
  std::printf("%s\n", j.dump().c_str());
  return 0;
}

// Before each case its name goes to the progress file, so bench.py can tell which case a crash
// belongs to and resume after it.
int Matrix() {
  MatrixOpts o;
  o.dir = Flag("dir", "/dev/shm/tenann_bench");
  o.build = !Has("read-only");
  o.keep = Has("keep") || !o.build;
  o.cache = Has("cache");
  mkdir(o.dir.c_str(), 0755);
  const auto cases = ReadCases(Flag("cases"));
  const int progress = Has("progress") ? open(Flag("progress").c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644) : -1;
  std::mutex mu;
  auto run = [&](const Case& c) {
    if (progress >= 0) {
      const std::string l = c.name + "\n";
      if (write(progress, l.data(), l.size()) < 0) perror("progress");
    }
    std::fprintf(stderr, "BEGIN %s\n", c.name.c_str());
    json r;
    try {
      r = RunMatrixCase(c, o);
    } catch (const tenann::Error& e) {
      r = json{{"name", c.name}, {"harness_exc", e.what()}};
    } catch (const std::exception& e) {
      r = json{{"name", c.name}, {"harness_exc", e.what()}};
    }
    std::lock_guard<std::mutex> l(mu);
    std::printf("%s\n", r.dump().c_str());
    std::fflush(stdout);
    std::fprintf(stderr, "END %s\n", c.name.c_str());
  };
  const int conc = std::stoi(Flag("concurrent", "0"));
  if (conc <= 0) {
    for (const auto& c : cases) run(c);
  } else {  // many builders at once, as a busy BE runs them
    std::atomic<size_t> next{0};
    std::vector<std::thread> ts;
    const int omp = std::stoi(Flag("omp", "4"));
    for (int t = 0; t < conc; t++)
      ts.emplace_back([&] {
        omp_set_num_threads(omp);
        for (size_t i; (i = next++) < cases.size();) run(cases[i]);
      });
    for (auto& t : ts) t.join();
  }
  return 0;
}

int Dataset() {
  Case c = Case::FromJson(json::parse(Flag("case")));
  DatasetOpts o;
  o.data = Flag("data");
  o.queries = Flag("queries");
  o.gt = Flag("gt");
  o.n = std::stoll(Flag("n"));
  o.nq = std::stoll(Flag("nq"));
  o.gt_k = std::stoi(Flag("gt-k", "100"));
  o.path = Flag("path");
  o.threads = std::stoi(Flag("threads", "4"));
  o.sweep = Ints(Flag("sweep", c.index == "hnsw" ? "40,100,200" : "8,16,32"));
  o.range_ranks = Ints(Flag("range-ranks", "10,50"));
  o.label = Flag("label");
  o.phase = Flag("phase", "all");
  o.reps = std::stoi(Flag("reps", "3"));
  c.n = int(o.n);
  return RunDataset(c, o);
}

int GroundTruth() {
  const int d = std::stoi(Flag("dim"));
  const int64_t n = std::stoll(Flag("n")), nq = std::stoll(Flag("nq"));
  const int k = std::stoi(Flag("k", "100"));
  auto rows = ReadF32(Flag("data"), n, d);
  auto qs = ReadF32(Flag("queries"), nq, d);
  auto top = BruteForceTopK(Flag("metric"), rows.data(), n, qs.data(), nq, d, k);
  FILE* f = fopen(Flag("out").c_str(), "wb");
  if (!f || fwrite(top.data(), sizeof(int64_t), top.size(), f) != top.size()) throw std::runtime_error("write gt");
  fclose(f);
  return 0;
}

int Generate() {
  const int64_t n = std::stoll(Flag("n"));
  const int d = std::stoi(Flag("dim"));
  WriteF32(Flag("out"), MakeRows(Flag("kind"), n, d, uint32_t(std::stoul(Flag("seed", "1")))));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: tenann_bench version|matrix|dataset|gt|gen --flag value ...\n");
    return 2;
  }
  const std::string cmd = argv[1];
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a.rfind("--", 0) != 0) continue;
    a = a.substr(2);
    const bool has_value = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
    g_flags[a] = has_value ? argv[++i] : "1";
  }
  tenann::SetGlobalIndexCache(tenann::DefaultIndexCache::GetGlobalInstance());
  omp_set_num_threads(std::stoi(Flag("omp", "1")));
  try {
    if (cmd == "version") return Version();
    if (cmd == "matrix") return Matrix();
    if (cmd == "dataset") return Dataset();
    if (cmd == "gt") return GroundTruth();
    if (cmd == "gen") return Generate();
  } catch (const tenann::Error& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
  return 2;
}
