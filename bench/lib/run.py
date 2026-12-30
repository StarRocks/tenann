"""Runs the driver. A matrix pass is split into shards; when a shard's process dies or a case hangs,
the case is recorded as a crash and the shard resumes after it, so one abort never hides the rest."""
import json
import os
import re
import signal
import subprocess
import threading
import time

import env as envmod

SANITIZER = re.compile(r'ERROR: AddressSanitizer|ERROR: LeakSanitizer|runtime error:|WARNING: ThreadSanitizer')


def _read_lines(path):
    try:
        with open(path, errors='replace') as f:
            return f.read().splitlines()
    except FileNotFoundError:
        return []


ALLOCATORS = re.compile(r'^(malloc|calloc|realloc|operator new|__interceptor_|__asan_|posix_memalign)')


def signature(report):
    """What a report is about, without addresses and line numbers, so the same problem matches on
    another version: '<file>: <ubsan message>' or '<Sanitizer: kind> <first non-allocator frames>'."""
    first = report[0]
    m = re.search(r'runtime error: (.*)', first)
    if m:
        loc = re.search(r'([^/\s]+\.(?:cc|cpp|h|hpp)):\d+', first)
        return '%s: %s' % (loc.group(1) if loc else '?', re.sub(r'0x[0-9a-f]+', 'ADDR', m.group(1))[:100])
    kind = re.search(r'ERROR: (\w+Sanitizer: .*?)(?: on | 0x|$)', first)
    frames = []
    for line in report[1:]:
        if ' in ' not in line:
            continue
        fn = line.split(' in ', 1)[1].split(' /')[0].split('(')[0].strip()
        if fn and not ALLOCATORS.match(fn):
            frames.append(fn)
        if len(frames) == 3:
            break
    return '%s %s' % (kind.group(1) if kind else first[:60], ' < '.join(frames))


def _parse_reports(lines, start_marker, end_marker):
    """Sanitizer reports attributed to the case or test that was running. Leak reports come at
    process exit and go to '<exit>'."""
    out, current, path, block = [], '<exit>', '', None
    for line in lines:
        name = start_marker(line)
        if name is not None:
            current, path = name, ''
            continue
        if end_marker(line):
            current, path = '<exit>', ''
            continue
        if line.startswith('PATH '):
            path = line[5:]
            continue
        if SANITIZER.search(line):
            owner = '<exit>' if 'LeakSanitizer' in line else current
            block = {'name': owner, 'path': path, 'report': [line.strip()]}
            out.append(block)
        elif block is not None and len(block['report']) < 12 and line.strip().startswith('#'):
            block['report'].append(line.strip())
    for b in out:
        b['signature'] = signature(b['report'])
    return out


def sanitizer_reports(stderr_path):
    return _parse_reports(_read_lines(stderr_path),
                          lambda l: l[6:] if l.startswith('BEGIN ') else None,
                          lambda l: l.startswith('END '))


def _shard_worker(driver, cases, tag, workdir, args, env, timeout, results, lock):
    pending = list(cases)
    attempt = 0
    while pending:
        attempt += 1
        base = os.path.join(workdir, '%s.%d' % (tag, attempt))
        case_file, progress, out_file, err_file = base + '.cases', base + '.progress', base + '.out', base + '.err'
        with open(case_file, 'w') as f:
            for c in pending:
                f.write(json.dumps(c) + '\n')
        if os.path.exists(progress):
            os.remove(progress)
        cmd = [driver, 'matrix', '--cases', case_file, '--progress', progress] + args
        with open(out_file, 'w') as fo, open(err_file, 'w') as fe:
            p = subprocess.Popen(envmod.asan_command(cmd, env), stdout=fo, stderr=fe, env=env, start_new_session=True)
            last_size, last_change, killed = -1, time.time(), False
            while p.poll() is None:
                time.sleep(0.3)
                size = os.path.getsize(progress) if os.path.exists(progress) else 0
                if size != last_size:
                    last_size, last_change = size, time.time()
                elif time.time() - last_change > timeout:
                    os.killpg(p.pid, signal.SIGKILL)
                    killed = True
                    p.wait()
        done = []
        for line in _read_lines(out_file):
            try:
                done.append(json.loads(line))
            except ValueError:
                pass
        started = _read_lines(progress)
        reports = sanitizer_reports(err_file)
        with lock:
            results['rows'].extend(done)
            results['sanitizer'].extend(reports)
        finished = {r['name'] for r in done}
        if p.returncode == 0 and not killed:
            pending = [c for c in pending if c['name'] not in finished]
            if pending:  # exited cleanly without running everything: should not happen
                with lock:
                    results['rows'].extend({'name': c['name'], 'crash': 'not run'} for c in pending)
            break
        crashed = next((n for n in reversed(started) if n not in finished), None)
        tail = [l for l in _read_lines(err_file) if not l.startswith(('BEGIN ', 'END ', 'WARNING clustering'))][-8:]
        what = 'timeout %ds' % timeout if killed else 'exit %d' % p.returncode
        with lock:
            results['rows'].append({'name': crashed or '<startup>', 'crash': what, 'stderr_tail': tail})
        if crashed is None:  # died before the first case: nothing to skip, give up on the shard
            with lock:
                results['rows'].extend({'name': c['name'], 'crash': 'not run'} for c in pending)
            break
        names = [c['name'] for c in pending]
        pending = pending[names.index(crashed) + 1:]


def run_matrix(driver, cases, out_path, workdir, args=(), shards=8, timeout=300, env=None):
    """Runs `cases` with `shards` processes; writes one JSON line per case to out_path and returns
    {'rows': [...], 'sanitizer': [...]}."""
    os.makedirs(workdir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(out_path))[0]
    results, lock = {'rows': [], 'sanitizer': []}, threading.Lock()
    threads = []
    for s in range(shards):
        part = cases[s::shards]
        if not part:
            continue
        t = threading.Thread(target=_shard_worker,
                             args=(driver, part, '%s.s%d' % (tag, s), workdir, list(args), env, timeout,
                                   results, lock))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    order = {c['name']: i for i, c in enumerate(cases)}
    results['rows'].sort(key=lambda r: order.get(r['name'], -1))
    with open(out_path, 'w') as f:
        for r in results['rows']:
            f.write(json.dumps(r) + '\n')
    with open(out_path.replace('.jsonl', '.sanitizer.jsonl'), 'w') as f:
        for r in results['sanitizer']:
            f.write(json.dumps(r) + '\n')
    return results


def run_dataset(driver, case, ds, index_path, label, threads, omp, timeout, env=None, sweep=None):
    """One build + evaluation of `case` on dataset `ds` (dict with data/queries/gt/n/nq paths), as two
    processes: build, then load and search. Returns the JSON lines the driver printed, plus a crash
    line if a process died."""
    base = [driver, 'dataset', '--case', json.dumps(case), '--data', ds['data'], '--queries', ds['queries'],
            '--gt', ds['gt'], '--n', str(ds['n']), '--nq', str(ds['nq']), '--path', index_path,
            '--threads', str(threads), '--omp', str(omp), '--label', label]
    if sweep:
        base += ['--sweep', sweep]
    rows = []
    for phase in ('build', 'search'):
        try:
            p = subprocess.run(base + ['--phase', phase], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                               timeout=timeout, universal_newlines=True)
            rc, out, err = p.returncode, p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            rc, out, err = 'timeout', (e.stdout or b'').decode(errors='replace'), ''
        for line in out.splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        if rc != 0:
            built_with_exc = phase == 'build' and any(r.get('build_exc') for r in rows)
            if not built_with_exc:
                tail = [l for l in err.splitlines() if not l.startswith('WARNING clustering')][-8:]
                rows.append({'kind': 'crash', 'name': case['name'], 'label': label, 'crash': '%s: %s' % (phase, rc),
                             'stderr_tail': tail})
            break
    if os.path.exists(index_path):
        os.remove(index_path)
    return rows


def run_ut(test_binary, out_json, log_path, repeat=1, env=None, timeout=3600):
    """Runs the gtest binary; returns {'failed': [...], 'sanitizer': [...], 'exit': rc, 'tests': n}."""
    cmd = [test_binary, '--gtest_output=json:' + out_json]
    if repeat > 1:
        cmd += ['--gtest_repeat=%d' % repeat, '--gtest_shuffle']
    with open(log_path, 'w') as log:
        try:
            rc = subprocess.run(envmod.asan_command(cmd, env), stdout=log, stderr=subprocess.STDOUT, env=env,
                                timeout=timeout, cwd=os.path.dirname(test_binary)).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    lines = _read_lines(log_path)
    failed = set()
    tests = 0
    for line in lines:
        m = re.match(r'\[ RUN      \] (\S+)', line)
        if m:
            tests += 1
        m = re.match(r'\[  FAILED  \] (\S+) \(', line)
        if m:
            failed.add(m.group(1))
    reports = _parse_reports(lines, lambda l: re.match(r'\[ RUN      \] (\S+)', l).group(1)
                             if l.startswith('[ RUN      ]') else None,
                             lambda l: l.startswith(('[       OK ]', '[  FAILED  ]')))
    return {'failed': sorted(failed), 'sanitizer': reports, 'exit': rc, 'tests': tests}
