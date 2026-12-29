"""Builds tenann versions and the bench driver against them, cached by source content.

A version is a git ref or a worktree path. A worktree with uncommitted changes is snapshotted
(tracked + untracked, .gitignore respected) into a git tree object, so the cache key is always the
exact source that was built.

Flavors:
  rel   Release, no tests: the library StarRocks links (see Target). Perf numbers only come from this
        flavor; WITH_TESTS=ON adds gcov instrumentation to the library itself.
  ut    Release with tests: runs tenann_test.
  asan  ASAN + UBSAN with tests: runs tenann_test and the matrix under sanitizers.
"""
import glob
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import env as envmod

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
SANITIZE = '-fsanitize=address,undefined -fno-omit-frame-pointer'

# Optional tenann features the driver uses when the version has them: (header, marker, define).
FEATURES = [
    ('tenann/store/index_file_reader.h', 'AllocateForRead', 'BENCH_HAS_ALLOCATE_FOR_READ'),
    ('tenann/store/index_file_reader.h', 'TryGetZeroCopyBuffer', 'BENCH_HAS_ZERO_COPY'),
]


def sh(cmd, cwd=None, env=None, log=None):
    out = subprocess.run(cmd, cwd=cwd, env=env, shell=isinstance(cmd, str), stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, universal_newlines=True)
    if log:
        with open(log, 'a') as f:
            f.write('$ %s\n%s\n' % (cmd if isinstance(cmd, str) else ' '.join(cmd), out.stdout))
    if out.returncode != 0:
        raise RuntimeError('command failed (%d): %s\n%s' % (out.returncode, cmd, out.stdout[-3000:]))
    return out.stdout.strip()


class Source:
    """One version of tenann: `tree` is the git tree object holding its exact source."""

    def __init__(self, spec, repo):
        self.spec = spec
        if os.path.isdir(spec):
            self.repo = sh(['git', '-C', spec, 'rev-parse', '--show-toplevel'])
            self.commit = sh(['git', '-C', self.repo, 'rev-parse', 'HEAD'])
            self.dirty = bool(sh(['git', '-C', self.repo, 'status', '--porcelain', '--untracked-files=normal']))
            self.tree = self._snapshot() if self.dirty else sh(['git', '-C', self.repo, 'rev-parse', 'HEAD^{tree}'])
        else:
            self.repo = repo
            self.commit = sh(['git', '-C', repo, 'rev-parse', spec + '^{commit}'])
            self.dirty = False
            self.tree = sh(['git', '-C', repo, 'rev-parse', spec + '^{tree}'])
        self.subject = sh(['git', '-C', self.repo, 'log', '-1', '--format=%s', self.commit])

    def _snapshot(self):
        """Tracked changes plus untracked files under 1 MB (new sources; not package tarballs)."""
        with tempfile.TemporaryDirectory() as d:
            env = dict(os.environ, GIT_INDEX_FILE=os.path.join(d, 'index'))
            sh(['git', '-C', self.repo, 'read-tree', 'HEAD'], env=env)
            sh(['git', '-C', self.repo, 'add', '-u'], env=env)
            others = sh(['git', '-C', self.repo, 'ls-files', '--others', '--exclude-standard'], env=env).splitlines()
            small = [f for f in others if os.path.isfile(os.path.join(self.repo, f)) and
                     os.path.getsize(os.path.join(self.repo, f)) < (1 << 20)]
            for i in range(0, len(small), 200):
                sh(['git', '-C', self.repo, 'add', '--'] + small[i:i + 200], env=env)
            return sh(['git', '-C', self.repo, 'write-tree'], env=env)

    @property
    def key(self):
        return self.tree[:12]

    def describe(self):
        return {'spec': self.spec, 'commit': self.commit[:12], 'tree': self.tree[:12], 'dirty': self.dirty,
                'subject': self.subject}


def thirdparty_key(tp):
    """Identifies a third-party install by its path and its libraries, so that a build cached against one
    install (say faiss before a patch) is not reused with another."""
    h = hashlib.sha1(os.path.realpath(tp).encode())
    for f in sorted(glob.glob(os.path.join(tp, 'lib*', '*.a'))):
        st = os.stat(f)
        h.update(('%s %d %d' % (os.path.basename(f), st.st_size, st.st_mtime_ns)).encode())
    return h.hexdigest()[:8]


class Target:
    """What build.sh and package.sh are asked for on this machine, and the libraries they leave: AVX2 on
    x86; on ARM the SVE package if the third-party install was built for it, otherwise the plain one."""

    def __init__(self, tp):
        if platform.machine() not in ('aarch64', 'arm64'):
            self.flags, self.lib, self.bundle = ['--with-avx2'], 'libtenann_avx2.a', 'libtenann-bundle-avx2.a'
            self.faiss = 'libfaiss.a'
        elif os.path.exists(os.path.join(tp, 'lib', 'libfaiss_sve.a')):
            self.flags, self.lib, self.bundle = ['--with-sve'], 'libtenann_sve.a', 'libtenann-bundle.a'
            self.faiss = 'libfaiss_sve.a'
        else:
            self.flags, self.lib, self.bundle = [], 'libtenann.a', 'libtenann-bundle.a'
            self.faiss = 'libfaiss.a'


class Builder:
    def __init__(self, cache_dir, thirdparty, jobs=12, gcc_home='/usr'):
        self.cache = cache_dir
        self.tp = thirdparty
        self.tp_key = thirdparty_key(thirdparty)
        self.target = Target(thirdparty)
        self.jobs = jobs
        self.gcc_home = gcc_home
        os.makedirs(os.path.join(cache_dir, 'builds'), exist_ok=True)

    def tree_dir(self, src, flavor):
        return os.path.join(self.cache, 'builds', '%s-%s-%s' % (src.key, self.tp_key, flavor))

    def build(self, src, flavor):
        """Exports and builds `src` once; returns the tree directory."""
        d = self.tree_dir(src, flavor)
        marker = os.path.join(d, '.bench_build_ok')
        if os.path.exists(marker):
            return d
        log = d + '.log'
        sh(['rm', '-rf', d])
        os.makedirs(d)
        sh('git -C %s archive %s | tar -x -C %s' % (src.repo, src.tree, d), log=log)
        os.symlink(self.tp, os.path.join(d, 'thirdparty', 'installed'))
        env = dict(os.environ, TENANN_GCC_HOME=self.gcc_home)
        flags = self.target.flags + ['-j', str(self.jobs)]
        if flavor in ('ut', 'asan'):
            flags.append('--with-tests')
        if flavor == 'asan':
            env['CXXFLAGS'] = SANITIZE
            env['LDFLAGS'] = SANITIZE
            env['ASAN_OPTIONS'] = envmod.asan_options()  # the build runs tenann_test to list the tests
        sh(envmod.asan_command(['bash', 'build.sh'] + flags, env), cwd=d, env=env, log=log)
        if flavor == 'rel':
            sh(['bash', 'package.sh'], cwd=d, env=env, log=log)
            sh('rm -rf tenann-v*', cwd=d)  # release tarball and its staging dir; only output/ is used
            check_no_gcov(d)
        with open(marker, 'w') as f:
            json.dump(src.describe(), f)
        return d

    def test_binary(self, src, flavor):
        hits = glob.glob(os.path.join(self.tree_dir(src, flavor), 'build_*', 'test', 'tenann_test'))
        if not hits:
            raise RuntimeError('tenann_test not found for %s-%s' % (src.key, flavor))
        return hits[0]

    def driver(self, src, flavor):
        """Compiles bench/src against a built tree; cached by tree, flavor and driver source."""
        d = self.tree_dir(src, flavor)
        defs = ['-D' + define for header, marker, define in FEATURES if _has(d, header, marker)]
        h = hashlib.sha1()
        for f in sorted(glob.glob(os.path.join(BENCH, 'src', '*'))):
            with open(f, 'rb') as fh:
                h.update(fh.read())
        h.update((' '.join(defs) + flavor + src.tree + self.tp_key).encode())
        out_dir = os.path.join(self.cache, 'drivers', '%s-%s-%s-%s' % (src.key, self.tp_key, flavor, h.hexdigest()[:10]))
        exe = os.path.join(out_dir, 'tenann_bench')
        if os.path.exists(exe):
            return exe
        os.makedirs(out_dir, exist_ok=True)
        fmt = (glob.glob(os.path.join(self.tp, 'lib64', 'libfmt.a')) + glob.glob(os.path.join(self.tp, 'lib', 'libfmt.a')))[0]
        cflags = ['-std=gnu++17', '-fopenmp', '-g', '-I' + d, '-I' + os.path.join(self.tp, 'include')] + defs
        if flavor == 'asan':
            cflags += ['-O1'] + SANITIZE.split()
            lib = os.path.join(d, 'output', 'lib', self.target.lib)
            blas = os.path.realpath(os.path.join(self.tp, 'lib', 'libopenblas.a'))
            libs = [lib, os.path.join(self.tp, 'lib', self.target.faiss), blas, fmt, '--coverage']
        else:
            cflags += ['-O2']
            libs = [os.path.join(d, 'output', 'lib', self.target.bundle), fmt, '-static-libstdc++',
                    '-static-libgcc']
        srcs = sorted(glob.glob(os.path.join(BENCH, 'src', '*.cc')))
        objs = [os.path.join(out_dir, os.path.basename(s) + '.o') for s in srcs]
        with ThreadPoolExecutor(len(srcs)) as ex:
            list(ex.map(lambda so: sh(['g++', '-c', so[0], '-o', so[1]] + cflags), zip(srcs, objs)))
        sh(['g++', '-o', exe + '.tmp'] + objs + cflags + libs + ['-lpthread', '-ldl', '-lm'])
        os.rename(exe + '.tmp', exe)
        return exe


    def prune(self, keep=8):
        """Removes all but the `keep` most recently used builds (each is about 2 GB)."""
        root = os.path.join(self.cache, 'builds')
        dirs = [os.path.join(root, x) for x in os.listdir(root) if os.path.isdir(os.path.join(root, x))]
        dirs.sort(key=lambda p: os.path.getmtime(os.path.join(p, '.bench_build_ok'))
                  if os.path.exists(os.path.join(p, '.bench_build_ok')) else 0, reverse=True)
        for p in dirs[keep:]:
            sh(['rm', '-rf', p, p + '.log'])

    def touch(self, src, flavor):
        marker = os.path.join(self.tree_dir(src, flavor), '.bench_build_ok')
        if os.path.exists(marker):
            os.utime(marker)


def _has(tree, header, marker):
    try:
        with open(os.path.join(tree, header)) as f:
            return marker in f.read()
    except FileNotFoundError:
        return False


def check_no_gcov(tree):
    """Refuses a library built with tests: gcov instrumentation makes timings meaningless."""
    for cache in glob.glob(os.path.join(tree, 'build_*', 'CMakeCache.txt')):
        with open(cache) as f:
            text = f.read()
        if 'WITH_TESTS:STRING=ON' in text or 'WITH_TESTS:BOOL=ON' in text or '-fprofile-arcs' in text:
            raise RuntimeError('%s was built with tests (gcov); perf numbers from it are invalid' % tree)
