#!/usr/bin/env python3
"""tenann regression bench: builds a base and a candidate, runs the same checks on both, and reports
PASS / WARN / FAIL. See bench/README.md.

  python3 bench/bench.py run --tier quick                 candidate = this worktree (with uncommitted
                                                          changes), base = its merge-base with origin/v0.5-dev
  python3 bench/bench.py run --tier full --base <ref> --cand <worktree|ref>
  python3 bench/bench.py run --tier quick --only matrix   matrix | ut | datasets, comma separated
  python3 bench/bench.py run --only datasets --datasets tight100k
  python3 bench/bench.py compare <run dir>                re-render summary.md from raw results
  python3 bench/bench.py cases [matrix|<dataset>]         print the expanded cases
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'lib'))

import build  # noqa: E402
import compare  # noqa: E402
import env as envmod  # noqa: E402
import report  # noqa: E402
import run  # noqa: E402
import suites  # noqa: E402

HOME = os.path.expanduser('~')


def log(msg):
    print('%s %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def load_known():
    with open(os.path.join(HERE, 'known_issues.json')) as f:
        return json.load(f)['issues']


def driver_info(exe):
    out = subprocess.run([exe, 'version'], stdout=subprocess.PIPE, universal_newlines=True).stdout
    return json.loads(out)


class Run:
    def __init__(self, a):
        self.a = a
        self.tiers = suites.load('tiers.json')
        self.tier = self.tiers['tiers'][a.tier]
        self.only = set(a.only.split(',')) if a.only else {'matrix', 'ut', 'datasets'}
        stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        self.builder = build.Builder(a.cache_dir, a.thirdparty, jobs=a.jobs)
        cand_spec = a.cand or build.sh(['git', '-C', HERE, 'rev-parse', '--show-toplevel'])
        self.cand = build.Source(cand_spec, a.repo)
        base_spec = a.base or build.sh(['git', '-C', self.cand.repo, 'merge-base', self.cand.commit, 'origin/v0.5-dev'])
        self.base = build.Source(base_spec, self.cand.repo)
        self.dir = os.path.join(a.out, '%s-%s-vs-%s' % (stamp, self.cand.key, self.base.key))
        self.raw = os.path.join(self.dir, 'raw')
        self.work = os.path.join(a.work_dir, 'tenann-bench-' + stamp)
        os.makedirs(self.raw)
        os.makedirs(self.work)
        self.t0 = time.time()
        self.env = {'tier': a.tier, 'started': datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                    'host': envmod.host(), 'load_start': round(envmod.load1(), 1), 'base': self.base.describe(),
                    'cand': self.cand.describe(), 'perf_can_fail': self.tier['perf_can_fail'], 'warnings': [],
                    'thirdparty': '%s (%s)' % (os.path.realpath(self.builder.tp), self.builder.tp_key),
                    'args': vars(a)}

    def save_env(self):
        with open(os.path.join(self.dir, 'env.json'), 'w') as f:
            json.dump(self.env, f, indent=1)

    # ------------------------------------------------------------ build
    def build_all(self):
        jobs = [(self.base, 'rel'), (self.cand, 'rel')]
        need_asan = 'ut' in self.only and self.tier['ut'].get('asan') or \
            'matrix' in self.only and any(p.startswith('asan') for p in self.tier['matrix'])
        # Base runs the same unit tests and sanitizer passes, so their findings can be told apart
        # from what the candidate introduced.
        if 'ut' in self.only and self.tier['ut'].get('rel'):
            jobs += [(self.base, 'ut'), (self.cand, 'ut')]
        if need_asan:
            jobs += [(self.base, 'asan'), (self.cand, 'asan')]
        log('building %s' % ', '.join('%s-%s' % (s.key, f) for s, f in jobs))
        with ThreadPoolExecutor(len(jobs)) as ex:
            list(ex.map(lambda sf: self.builder.build(*sf), jobs))
        for s, f in jobs:
            self.builder.touch(s, f)
        self.drv = {'base': self.builder.driver(self.base, 'rel'), 'cand': self.builder.driver(self.cand, 'rel')}
        if need_asan:
            self.drv['asan'] = self.builder.driver(self.cand, 'asan')
            self.drv['base_asan'] = self.builder.driver(self.base, 'asan')
        self.env['driver_base'] = driver_info(self.drv['base'])
        self.env['driver_cand'] = driver_info(self.drv['cand'])
        self.builder.prune(self.a.keep_builds)
        log('builds ready')

    # ------------------------------------------------------------ matrix
    def matrix(self):
        cases = suites.expand_matrix()
        passes = self.tier['matrix']
        sh = self.a.shards
        omp1 = {'OMP_NUM_THREADS': '1'}
        asan_env = {'ASAN_OPTIONS': envmod.asan_options() + ':print_summary=1', 'UBSAN_OPTIONS': 'print_stacktrace=1',
                    'GCOV_PREFIX': os.path.join(self.work, 'gcov')}
        envx = lambda extra: dict(os.environ, **extra)
        out = lambda p: os.path.join(self.raw, 'matrix_%s.jsonl' % p)
        work = os.path.join(self.work, 'matrix')

        def mrun(tag, driver, args, extra_env=None, timeout=300, shards=sh, which=cases):
            t = time.time()
            res = run.run_matrix(driver, which, out(tag), work, args=args, shards=shards, timeout=timeout,
                                 env=envx(extra_env or omp1))
            crashes = sum(1 for r in res['rows'] if r.get('crash'))
            log('matrix %-18s %4d cases, %d process deaths, %d sanitizer reports, %.0fs' % (
                tag, len(res['rows']), crashes, len(res['sanitizer']), time.time() - t))

        def both(tag_b, tag_c, args_b, args_c, **kw):
            ts = [threading.Thread(target=mrun, args=(tag_b, self.drv['base'], args_b), kwargs=kw),
                  threading.Thread(target=mrun, args=(tag_c, self.drv['cand'], args_c), kwargs=kw)]
            [t.start() for t in ts]
            [t.join() for t in ts]

        d = lambda name: os.path.join(self.work, name)
        log('matrix: %d cases per pass' % len(cases))
        keep = ['--keep'] if 'cross' in passes else []
        both('base', 'cand', ['--dir', d('vi_base'), '--omp', '1'] + keep, ['--dir', d('vi_cand'), '--omp', '1'] + keep)
        if 'cross' in passes:
            both('x_base_reads_cand', 'x_cand_reads_base', ['--dir', d('vi_cand'), '--read-only'],
                 ['--dir', d('vi_base'), '--read-only'])
            shutil.rmtree(d('vi_base'), ignore_errors=True)
            shutil.rmtree(d('vi_cand'), ignore_errors=True)
        if 'omp4' in passes:
            both('base_omp4', 'cand_omp4', ['--dir', d('vi_b4'), '--omp', '4'], ['--dir', d('vi_c4'), '--omp', '4'],
                 extra_env={'OMP_NUM_THREADS': '4'})
        if 'cache' in passes:
            both('base_cache', 'cand_cache', ['--dir', d('vi_bc'), '--cache'], ['--dir', d('vi_cc'), '--cache'])
        for p, omp in (('asan', '1'), ('asan_omp4', '4')):
            if p not in passes:
                continue
            e = dict(asan_env, OMP_NUM_THREADS=omp)
            ts = [threading.Thread(target=mrun, args=('base_' + p, self.drv['base_asan'],
                                                      ['--dir', d('vi_b' + p), '--omp', omp], e),
                                   kwargs={'timeout': 900, 'shards': sh}),
                  threading.Thread(target=mrun, args=(p, self.drv['asan'], ['--dir', d('vi_c' + p), '--omp', omp], e),
                                   kwargs={'timeout': 900, 'shards': sh})]
            [t.start() for t in ts]
            [t.join() for t in ts]
        if 'asan_concurrent' in passes:
            big = [c for c in cases if c['n'] >= 2000 and c['data'] in ('gauss', 'clustered')][:64]
            mrun('asan_concurrent', self.drv['asan'], ['--dir', d('vi_ac'), '--concurrent', '16', '--omp', '4'],
                 dict(asan_env, OMP_NUM_THREADS='4'), timeout=1800, shards=1, which=big)

    # ------------------------------------------------------------ unit tests
    def ut(self):
        def one(side, src, flavor, repeat):
            binary = self.builder.test_binary(src, 'ut' if flavor == 'rel' else 'asan')
            t = time.time()
            tag = flavor if side == 'cand' else 'base_' + flavor
            e = dict(os.environ, GCOV_PREFIX=os.path.join(self.work, 'gcov', tag),
                     ASAN_OPTIONS=envmod.asan_options(), UBSAN_OPTIONS='print_stacktrace=1')
            res = run.run_ut(binary, os.path.join(self.work, 'ut_%s.gtest.json' % tag),
                             os.path.join(self.raw, 'ut_%s.log' % tag), repeat=repeat, env=e)
            with open(os.path.join(self.raw, 'ut_%s.json' % tag), 'w') as f:
                json.dump(res, f)
            log('ut %-4s %-4s x%d: %d tests run, %d failed, %d sanitizer reports, exit %s, %.0fs' % (
                side, flavor, repeat, res['tests'], len(res['failed']), len(res['sanitizer']), res['exit'],
                time.time() - t))

        # One at a time: the tests write fixed paths under /tmp and collide when run side by side.
        for flavor, repeat in self.tier['ut'].items():
            if repeat:
                one('base', self.base, flavor, 1)
                one('cand', self.cand, flavor, repeat)

    # ------------------------------------------------------------ datasets
    def prepare_dataset(self, name):
        ds = dict(self.tiers['datasets'][name])
        ddir = os.path.join(self.a.cache_dir, 'data')
        os.makedirs(ddir, exist_ok=True)
        if 'synthetic' in ds:
            # gen2: generator version; bump it when MakeRows changes so cached files are regenerated
            base = os.path.join(ddir, '%s_%d_%d_%d_gen2' % (ds['synthetic'], ds['n'], ds['dim'], ds['seed']))
            ds['data'], ds['queries'] = base + '.f32', base + '_q.f32'
            if not os.path.exists(ds['queries']):
                both = base + '_all.f32'
                build.sh([self.drv['cand'], 'gen', '--kind', ds['synthetic'], '--n', str(ds['n'] + ds['nq']),
                          '--dim', str(ds['dim']), '--seed', str(ds['seed']), '--out', both])
                row = ds['dim'] * 4
                with open(both, 'rb') as f:
                    blob = f.read()
                with open(ds['data'], 'wb') as f:
                    f.write(blob[:ds['n'] * row])
                with open(ds['queries'], 'wb') as f:
                    f.write(blob[ds['n'] * row:])
                os.remove(both)
        else:
            for k in ('data', 'queries'):
                ds[k] = ds[k].format(data_dir=self.a.data_dir)
                if not os.path.exists(ds[k]):
                    return None
        st = os.stat(ds['data'])
        key = hashlib.sha1(('%s %d %d %d %d %s' % (ds['data'], st.st_size, st.st_mtime, ds['n'], ds['nq'],
                                                    ds['metric'])).encode()).hexdigest()[:12]
        ds['gt'] = os.path.join(ddir, 'gt_%s_%s.bin' % (name, key))
        if not os.path.exists(ds['gt']):
            log('ground truth for %s' % name)
            build.sh([self.drv['cand'], 'gt', '--data', ds['data'], '--queries', ds['queries'], '--n', str(ds['n']),
                      '--nq', str(ds['nq']), '--dim', str(ds['dim']), '--metric', ds['metric'], '--k', '100',
                      '--out', ds['gt'] + '.tmp', '--omp', '32'])
            os.rename(ds['gt'] + '.tmp', ds['gt'])
        return ds

    def datasets(self):
        out = os.path.join(self.raw, 'datasets.jsonl')
        names = self.a.datasets.split(',') if self.a.datasets else self.tier['datasets']
        for name in names:
            ds = self.prepare_dataset(name)
            if ds is None:
                msg = 'dataset %s skipped: files missing under %s' % (name, self.a.data_dir)
                self.env['warnings'].append(msg)
                log(msg)
                continue
            timeout = 900 if ds['n'] <= 200000 else 5400
            for case in suites.dataset_cases(self.tiers, name):
                t = time.time()
                for rnd in range(1, self.tier['rounds'] + 1):
                    order = ('base', 'cand') if rnd % 2 else ('cand', 'base')
                    for side in order:
                        rows = run.run_dataset(self.drv[side], case, ds,
                                               os.path.join(self.work, '%s.%s.vi' % (case['name'], side)),
                                               '%s:%d' % (side, rnd), self.tier['search_threads'],
                                               self.tier['build_omp'], timeout)
                        with open(out, 'a') as f:
                            for r in rows:
                                f.write(json.dumps(r) + '\n')
                log('dataset %-40s %.0fs' % (case['name'], time.time() - t))

    # ------------------------------------------------------------ all
    def go(self):
        log('run dir %s' % self.dir)
        log('base %s %s | cand %s %s%s' % (self.base.commit[:12], self.base.subject, self.cand.commit[:12],
                                           self.cand.subject, ' + uncommitted changes' if self.cand.dirty else ''))
        self.save_env()
        try:
            self.build_all()
            self.save_env()
            if 'matrix' in self.only:
                self.matrix()
            if 'ut' in self.only:
                self.ut()
            if 'datasets' in self.only:
                self.datasets()
        finally:
            self.env['load_end'] = round(envmod.load1(), 1)
            self.env['minutes'] = round((time.time() - self.t0) / 60, 1)
            self.save_env()
            if not self.a.keep_work:
                shutil.rmtree(self.work, ignore_errors=True)
        return summarize(self.dir)


def summarize(run_dir):
    tiers = suites.load('tiers.json')
    res = compare.compare_run(run_dir, tiers, load_known())
    md = os.path.join(run_dir, 'summary.md')
    report.render(res, md)
    publish = os.environ.get('TENANN_BENCH_HTML')  # e.g. a directory a local web server serves
    if publish:
        os.makedirs(publish, exist_ok=True)
        shutil.copy(os.path.join(run_dir, 'summary.html'),
                    os.path.join(publish, os.path.basename(os.path.normpath(run_dir)) + '.html'))
    counts = {}
    for i in res['findings']:
        counts[i['level']] = counts.get(i['level'], 0) + 1
    log('%s  %s  %s' % (res['verdict'], ' '.join('%s=%d' % kv for kv in sorted(counts.items())), md))
    return 1 if res['verdict'] == 'FAIL' else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd')
    r = sub.add_parser('run')
    r.add_argument('--tier', choices=['quick', 'full'], default='quick')
    r.add_argument('--base', help='git ref or worktree path; default: merge-base with origin/v0.5-dev')
    r.add_argument('--cand', help='git ref or worktree path; default: the worktree this bench lives in')
    r.add_argument('--repo', default=os.path.join(HOME, 'tenann'), help='repository refs are resolved in')
    r.add_argument('--only', help='comma separated: matrix,ut,datasets')
    r.add_argument('--datasets', help='comma separated dataset names, overriding the tier list')
    r.add_argument('--out', default=os.environ.get('TENANN_BENCH_OUT', os.path.join(HOME, 'tenann-bench-runs')))
    r.add_argument('--data-dir', default=os.environ.get('TENANN_BENCH_DATA', os.path.join(HOME, 'tenann-bench-data')))
    r.add_argument('--cache-dir', default=os.environ.get('TENANN_BENCH_CACHE', os.path.join(HOME, '.cache', 'tenann-bench')))
    r.add_argument('--work-dir', default='/dev/shm', help='index files of the run; removed afterwards')
    r.add_argument('--thirdparty', default=os.environ.get('TENANN_THIRDPARTY',
                                                          os.path.join(HOME, 'tenann', 'thirdparty', 'installed')))
    r.add_argument('--jobs', type=int, default=12, help='make -j per build')
    r.add_argument('--shards', type=int, default=8, help='driver processes per matrix pass')
    r.add_argument('--keep-builds', type=int, default=8)
    r.add_argument('--keep-work', action='store_true')
    r.add_argument('--force', action='store_true', help='run even when the machine looks busy')
    c = sub.add_parser('compare')
    c.add_argument('run_dir')
    k = sub.add_parser('cases')
    k.add_argument('what', nargs='?', default='matrix')
    a = p.parse_args()
    if a.cmd == 'compare':
        return summarize(a.run_dir)
    if a.cmd == 'cases':
        cases = suites.expand_matrix() if a.what == 'matrix' else suites.dataset_cases(suites.load('tiers.json'), a.what)
        for case in cases:
            print(json.dumps(case))
        return 0
    if a.cmd != 'run':
        p.print_help()
        return 2
    busy = envmod.check(suites.load('tiers.json')['machine'], a.tier)
    if busy and not a.force:
        print('machine looks busy: %s\nrerun with --force to run anyway' % '; '.join(busy))
        return 3
    return Run(a).go()


if __name__ == '__main__':
    sys.exit(main())
