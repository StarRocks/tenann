# tenann regression bench

One command that checks a tenann change for correctness, recall and performance against the version
it is based on. Run the quick tier after every change and the full tier before merging.

```bash
python3 bench/bench.py run --tier quick     # about 20 minutes
python3 bench/bench.py run --tier full      # about 75 minutes (Cohere 1M)
```

By default the candidate is the worktree `bench/` lives in, uncommitted changes included, and the
base is its merge-base with `origin/v0.5-dev`. Both can be any git ref or worktree path:

```bash
python3 bench/bench.py run --tier quick --base v0.5-dev --cand ~/tenann-wt/my-fix
python3 bench/bench.py run --tier quick --only matrix          # matrix | ut | datasets
python3 bench/bench.py compare ~/tenann-bench-runs/<run>       # re-render summary.md from raw results
python3 bench/bench.py cases matrix | wc -l                    # see the expanded cases
```

The run ends with `PASS`, `WARN` or `FAIL` and the path of `summary.md`; the exit code is 1 on `FAIL`.

## Prerequisites

- Third-party libraries built once (`thirdparty/build-thirdparty.sh`). The bench uses
  `~/tenann/thirdparty/installed`, or `--thirdparty` / `$TENANN_THIRDPARTY`.
- An x86 machine with AVX2, or an ARM one. On ARM the bench measures the SVE package if the third-party
  install was built with `FAISS_OPT_LEVEL_OVERRIDE=sve`, and the plain package otherwise.
- A compiler that `build.sh` accepts with `TENANN_GCC_HOME=/usr`.
- For the Cohere datasets, `cohere1m.f32` and `cohere1m_q.f32` (raw float32 rows, 768 dims) in
  `~/tenann-bench-data`, or `--data-dir` / `$TENANN_BENCH_DATA`. They come from the VectorDBBench
  Cohere 1M set (`.../assets.zilliz.com/benchmark/cohere_medium_1m/shuffle_train.parquet` and
  `test.parquet`): write the embedding column of each as float32 rows. Without them the Cohere
  datasets are skipped and the run reports a warning.
- Free memory: 16 GB for quick, 40 GB for full. The bench refuses to start when the load is above
  half the cores (`--force` overrides).

Builds are cached by source content and third-party install under `~/.cache/tenann-bench` (about 2 GB each; the 8 most
recently used are kept), so the base is built once.

## What runs

| Part | What | Quick | Full |
|---|---|---|---|
| Unit tests | `tenann_test`, Release with tests and ASAN+UBSAN with tests | once each | Release 10 times shuffled, ASAN once |
| Matrix | ~1900 small synthetic cases (below), each built, read back through every read path and searched | all passes | all passes |
| Datasets | real and hard synthetic data, StarRocks feeding, recall / range / scores / performance | Cohere 100k, dominant 100k, tight 100k | Cohere 1M, dominant 100k, tight 100k |

Matrix passes, all on the same case list:

| Pass | Driver | Purpose |
|---|---|---|
| base, cand | Release, 1 OpenMP thread | the reference comparison; single-threaded builds are deterministic, so files can be compared byte for byte |
| x_base_reads_cand, x_cand_reads_base | Release, read only | each version reads the files the other wrote (rollback and upgrade) |
| base_omp4, cand_omp4 | Release, 4 threads | multi-threaded build paths |
| base_cache, cand_cache | Release, write_index_cache | the index left in the cache by the build must equal the file |
| asan, asan_omp4 | ASAN+UBSAN | memory errors and undefined behavior |
| asan_concurrent | ASAN+UBSAN, 16 builders x 4 threads | builders running side by side, as on a busy BE |

Matrix cases (`suites/matrix.json`): 8 index configs (HNSW flat / SQ8 / SQ4 / PQ 8x8 / PQ 8x4,
IVF-PQ, IVF-SQ 8 / 4 bit) x 6 metrics (l2, ip, cosine with l2 or ip backend, normalized or not), each
run with the defaults and then with one axis changed at a time: row ids and null flags, flush
threshold, number of Flush calls, 12 data kinds (including inf, nan, 1e30, 1e-30, constant, duplicate
and zero rows), row count 0 to 5000, dimension 1 to 768, batch size, int8 build off, no memory
accountant; plus 200 seeded random combinations. A case name lists all of that, for example
`hnsw-pq8x4.cos-ip.ids-null.f1000.twice.n2000.gauss.d64`, and its data seed is a hash of the name.

Every matrix case reads the index through each read path StarRocks uses: tenann reading the file;
an external reader that supplies the memory faiss deserializes into (`AllocateForRead`); one that
offers the whole file for zero-copy (HNSW); the block cache (IVF-PQ); and, in the cache pass, the
index the build put in the cache. It searches with 30 rows that must find themselves, and on
well-behaved data with 20 noisy queries: k-NN, k-NN through an `IdFilter`, and a range search with
the exact 10th score as threshold.

Dataset configs (`suites/tiers.json`): on Cohere, HNSW flat / SQ8 / SQ4 / PQ96 with the cosine
l2 and ip backends, HNSW flat L2, IVF-PQ and IVF-SQ; on two synthetic L2 sets where 8-bit build
distances lost the most recall (dominant: one of 128 dimensions 100x the others; tight: 1000 clusters
whose members sit 0.001 from the center), HNSW flat with and without int8 build distances and SQ8. Rows go in the way StarRocks feeds them (4096-row batches,
custom row ids = offsets, null flags all zero, a flush every 262144 rows). Each config is built
twice per version, base and candidate interleaved (A B, B A), with 4 build threads and 4 search
threads. The build and the searches run in separate processes, so loading and searching do not
inherit the heap the build left behind (a builder that returns its memory to the OS would otherwise
make the next load look slower). Single-thread latency and QPS come from 3 passes over the queries;
throughput from 4 searchers sharing 3 passes.

## How results are judged

All rules are in `lib/compare.py`; thresholds in `suites/tiers.json`.

| Level | Meaning |
|---|---|
| FAIL | a problem the candidate introduced |
| WARN | needs a human look (performance, range results, recall on tiny synthetic sets) |
| KNOWN | a candidate-side problem listed in `known_issues.json` |
| PRE | the same problem on base |
| IMPROVED | better than base beyond noise |
| CHANGED | different but not better or worse by itself: a different index was built, scores moved |

Correctness, FAIL unless base has it too:

- a process death or a hang (each case runs with a timeout; the shard resumes after it);
- a new exception on build, read, k-NN, filtered k-NN or range search;
- `ntotal` different from the rows added; stored row ids different from the ids added; HNSW
  neighbor ids out of range; an index with rows that is not trained; the memory accountant not
  back to 0 after `Close`;
- a result with an id that was never added or was null, a duplicate id, scores out of order, an id
  the `IdFilter` rejects, or a range result beyond the threshold;
- read paths disagreeing with each other, or the cached index differing from the file;
- a version unable to read the other version's file;
- a sanitizer report; a failed unit test.

Quality and performance against base:

- recall@10 on a dataset: each version is built twice, noise is the larger spread between its two
  rounds; a drop of more than max(0.005, 2 x noise) is FAIL, a gain as large is IMPROVED;
- range recall and precision (threshold per query = exact score of its 10th or 50th neighbor):
  a drop of more than max(0.01, 2 x noise) is WARN, since a deliberate score change moves them;
- mean |returned score - exact score| up by more than max(0.005, 5% of base): WARN;
- build peak RSS, memory accountant peak, file size up by more than 2%: FAIL in the full tier, WARN
  in quick;
- build time, CPU time, load time, QPS, p99 latency: these move with the machine, so a change counts
  only when every candidate round lies on the same side of every base round and the median moved by
  more than the threshold and by more than 2 x the spread of either side. Thresholds: full tier WARN
  at 10%, FAIL at 20%; quick tier (100k rows, short runs) WARN at 15% and never FAIL; p99 gets twice
  the threshold. On the development machine (96 cores, shared), identical builds differed by up to 8%
  in QPS and 18% in p99 between runs, so smaller changes cannot be told from noise there;
- matrix cases on synthetic data: recall down by more than 0.1 or 3 fewer self hits is WARN;
- the same file read by the other version returning different k-NN ids: WARN; different range
  results or moved scores: CHANGED, summed per config.

## Guards

- **No timings from instrumented libraries.** `build.sh --with-tests` adds gcov to the library
  itself and makes builds several times slower. Datasets run on a Release build without tests, and
  the bench refuses one whose CMake cache says `WITH_TESTS=ON`.
- **Same index or no comparison.** After every build the file is read back with faiss: class chain,
  physical metric, quantizer type, PQ shape, nlist. When base and candidate built different things
  (a base ignoring an option it does not know, for example), the case is CHANGED and its recall is
  not compared.
- **Crashes do not hide other cases.** Each driver process writes the case it starts to a progress
  file; when it dies, the case is recorded and the shard restarts after it.
- **Busy machine.** The run refuses to start above half a load per core and records the load at
  start and end.

## Layout

| File | Does |
|---|---|
| `bench.py` | command line; builds, runs every part, writes the run directory |
| `lib/build.py` | snapshots a version, builds rel / ut / asan flavors, compiles the driver against each |
| `lib/suites.py` | expands `suites/*.json` into driver cases |
| `lib/run.py` | runs the driver: shards, progress file, crash and timeout handling, sanitizer reports |
| `lib/compare.py` | all judging rules |
| `lib/report.py` | `summary.md` and `summary.json` |
| `src/main.cc` | driver entry: `version`, `matrix`, `dataset`, `gt`, `gen` |
| `src/case.*` | a case and its `IndexMeta` |
| `src/data.*` | synthetic data, f32 files, exact scores, brute-force ground truth |
| `src/feed.*` | builds an index the way StarRocks feeds it, with timing, RSS and the accountant |
| `src/probe.*` | reads the file back with faiss |
| `src/readers.*` | the read paths |
| `src/eval.*` | checks one result: invariants, recall, scores |
| `src/matrix.*`, `src/quality.*` | the two driver modes |

The driver source is compiled against every version under test. Optional tenann features are
detected in the version's headers (`FEATURES` in `lib/build.py`) and switched on with
`-DBENCH_HAS_*`, so the bench also runs against versions that predate them.

A run directory (`~/tenann-bench-runs/<time>-<cand>-vs-<base>/`) holds `summary.md` (also as a
standalone `summary.html`), `summary.json`, `env.json` (versions, flags, SIMD level, host, load) and
`raw/` (one JSON line per case or measurement, unit test logs). With `$TENANN_BENCH_HTML` set, the
HTML page is also copied there as `<run>.html`, for a directory a web server publishes.

## Extending

- **A new option or data shape**: add the value to an axis in `suites/matrix.json`, or a new axis
  (add it to `Case` in `src/case.*`, to `matrix_name` in `lib/suites.py`, and use it in
  `src/feed.cc` or `src/data.cc`).
- **A new index config**: add it to `configs` in `suites/matrix.json` and, for recall and
  performance, to `configs` in `suites/tiers.json`.
- **A new check**: compute it in the driver (one more field in the result line), then add the rule
  to `lib/compare.py` and a line to "How results are judged" above.
- **A pre-existing problem the bench keeps reporting**: add it to `known_issues.json` with the reason
  and, when there is one, the issue or PR that tracks it. Remove the entry once it is fixed.
