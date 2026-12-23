"""Turns the raw results of a run into findings. Every rule lives here; README.md lists them.

Levels:
  FAIL      a problem the candidate introduced
  WARN      a change that needs a human look (performance, range results, synthetic-data recall)
  KNOWN     a candidate-side problem listed in known_issues.json
  PRE       the same problem on base (pre-existing)
  IMPROVED  better than base beyond noise
  CHANGED   a difference that is neither better nor worse by itself (config, scores)
"""
import collections
import json
import os
import re
import statistics

LEVELS = ['FAIL', 'WARN', 'KNOWN', 'PRE', 'IMPROVED', 'CHANGED']


def load_jsonl(path):
    if not os.path.exists(path):
        return None
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def by_name(rows):
    return {r['name']: r for r in rows or []}


def group_of(name):
    """hnsw-sq4.cos-l2.ids-null... -> 'hnsw-sq4 cos-l2'"""
    p = name.split('.')
    return ' '.join(p[:2])


class Findings:
    def __init__(self, known):
        self.items = []
        self.known = known

    def add(self, level, area, name, what, **extra):
        self.items.append(dict(level=level, area=area, name=name, what=what, **extra))

    def match_known(self, area, kind, name, text):
        for k in self.known:
            if k.get('area', area) != area or k.get('kind', kind) != kind:
                continue
            if 'name' in k and not re.search(k['name'], name or ''):
                continue
            if 'text' in k and not re.search(k['text'], text or ''):
                continue
            return k['id']
        return None

    def problem(self, area, kind, name, what, text='', on_base=False, **extra):
        """A candidate-side problem: PRE when base has it too, KNOWN when listed, else FAIL."""
        if on_base:
            self.add('PRE', area, name, what, **extra)
            return
        k = self.match_known(area, kind, name, text or what)
        if k:
            self.add('KNOWN', area, name, what, known=k, **extra)
        else:
            self.add('FAIL', area, name, what, detail=text, **extra)

    def verdict(self):
        levels = {i['level'] for i in self.items}
        return 'FAIL' if 'FAIL' in levels else 'WARN' if 'WARN' in levels else 'PASS'


# ---------------------------------------------------------------- matrix

def _norm_msg(m):
    """The message without its timestamp, source location and build paths."""
    m = (m or '').split('Error:')[-1]
    m = re.sub(r'\S*/\S+', '', m)
    return re.sub(r'\s+', ' ', m).strip()[:160]


def invariants(r):
    """(key, what, text) for every invariant the row violates. `key` matches the same violation
    on the other version."""
    out = []
    p = r.get('probe', {})
    if 'probe_exc' in p:
        out.append(('probe_exc', 'faiss cannot read the file', p['probe_exc']))
    if 'ntotal' in p and p['ntotal'] != r.get('want_ntotal'):
        out.append(('ntotal', 'ntotal %s, %s live rows added' % (p['ntotal'], r.get('want_ntotal')), ''))
    if p.get('ids_ok') is False:
        out.append(('ids', 'row ids stored in the file differ from the ids added', ''))
    if p.get('bad_nbrs', 0) > 0:
        out.append(('nbrs', 'HNSW neighbor ids out of range: %d' % p['bad_nbrs'], ''))
    if p.get('ntotal', 0) > 0 and p.get('trained') is False:
        out.append(('trained', 'index has rows but is not trained', ''))
    if r.get('acct_final', 0) != 0:
        out.append(('acct', 'memory accountant left at %d bytes after Close' % r['acct_final'], ''))
    if r.get('readpath_mismatch'):
        out.append(('readpath', 'read paths disagree with the file read: ' + ','.join(r['readpath_mismatch']), ''))
    for path, pj in sorted(r.get('paths', {}).items()):
        for op in ('read', 'ann', 'filter', 'range'):
            if pj.get(op + '_exc'):
                out.append(('%s:%s_exc' % (path, op), '%s read path: %s throws' % (path, op), pj[op + '_exc']))
        for k in ('bad_ids', 'dup_ids', 'unsorted', 'filter_viol', 'range_viol',
                  'f_bad_ids', 'f_dup_ids', 'f_unsorted', 'f_filter_viol'):
            if pj.get(k, 0) > 0:
                out.append(('%s:%s' % (path, k), '%s read path: %s = %d' % (path, k, pj[k]), ''))
    return out


def _crash_text(r):
    return ' '.join(r.get('stderr_tail', [])) + ' ' + r.get('crash', '')


def compare_matrix(F, area, base, cand, th, per_case_quality=True):
    """Same cases built and read by base and by cand. Multi-threaded builds are not deterministic,
    so their per-case recall is only aggregated (per_case_quality=False)."""
    b, c = by_name(base), by_name(cand)
    stats = collections.defaultdict(collections.Counter)
    quality = collections.defaultdict(lambda: collections.defaultdict(list))
    for name, cr in c.items():
        br = b.get(name, {})
        g = group_of(name)
        stats[g]['cases'] += 1
        if cr.get('crash'):
            F.problem(area, 'crash', name, 'process died: ' + cr['crash'], _crash_text(cr),
                      on_base=bool(br.get('crash')))
            continue
        if br.get('crash'):
            F.add('IMPROVED', area, name, 'base crashed (%s), candidate does not' % br['crash'])
        if cr.get('harness_exc'):
            F.add('FAIL', area, name, 'bench harness exception: ' + cr['harness_exc'])
            continue
        ce, be = cr.get('build_exc', ''), br.get('build_exc', '')
        if ce and not be:
            F.problem(area, 'build_exc', name, 'new build exception', ce)
            continue
        if be and not ce and br:
            F.add('IMPROVED', area, name, 'base threw on build, candidate builds', base=be)
        if ce:
            stats[g]['build_exc'] += 1
            if _norm_msg(ce) != _norm_msg(be):
                F.add('CHANGED', area, name, 'build exception message changed', base=be, cand=ce)
            continue
        base_keys = {k for k, _, _ in invariants(br)} if br else set()
        for key, what, text in invariants(cr):
            kind = 'read_exc' if key.endswith('_exc') else 'invariant'
            F.problem(area, kind, name, what, text, on_base=key in base_keys)
        if not br or br.get('build_exc') or br.get('crash'):
            continue
        cfg_b = {k: br.get('probe', {}).get(k) for k in ('chain', 'faiss_metric', 'qtype', 'pq_m', 'pq_nbits', 'nlist')}
        cfg_c = {k: cr.get('probe', {}).get(k) for k in cfg_b}
        if cfg_b != cfg_c:
            F.add('CHANGED', area, name, 'built a different index', base=cfg_b, cand=cfg_c)
            continue
        stats[g]['same_file' if br.get('md5') == cr.get('md5') else 'diff_file'] += 1
        fb, fc = br.get('paths', {}).get('file', {}), cr.get('paths', {}).get('file', {})
        for k in ('recall', 'f_recall', 'range_recall', 'range_prec', 'score_abs'):
            if k in fb and k in fc:
                quality[g][k].append((fb[k], fc[k]))
        if not per_case_quality:
            continue
        for k in ('recall', 'f_recall'):
            if k in fb and k in fc and fc[k] < fb[k] - th['matrix_recall_drop']:
                F.add('WARN', area, name, '%s %.3f -> %.3f' % (k, fb[k], fc[k]))
        if fc.get('self_hits', 0) < fb.get('self_hits', 0) - th['matrix_self_drop']:
            F.add('WARN', area, name, 'self hits %d -> %d of %d' % (fb['self_hits'], fc['self_hits'], fc['self_asked']))
    for name in set(b) - set(c):
        F.add('FAIL', area, name, 'case missing from the candidate run')
    table = []
    for g in sorted(stats):
        row = {'group': g, **stats[g]}
        for k, pairs in quality[g].items():
            row[k] = (statistics.mean(p[0] for p in pairs), statistics.mean(p[1] for p in pairs))
        table.append(row)
    return table


def compare_cross(F, area, writer_rows, reader_rows, who):
    """Files written by one version read by the other (`reader_rows`), against the writer's own read."""
    w, x = by_name(writer_rows), by_name(reader_rows)
    changed = collections.defaultdict(list)
    for name, wr in w.items():
        if wr.get('crash') or wr.get('build_exc') or wr.get('harness_exc'):
            continue
        xr = x.get(name)
        if xr is None or xr.get('missing'):
            F.add('FAIL', area, name, '%s: file not read' % who)
            continue
        if xr.get('crash'):
            F.problem(area, 'crash', name, '%s: reader died: %s' % (who, xr['crash']), _crash_text(xr))
            continue
        fw, fx = wr.get('paths', {}).get('file', {}), xr.get('paths', {}).get('file', {})
        if fx.get('read_exc') and not fw.get('read_exc'):
            F.problem(area, 'read_exc', name, '%s: cannot read the file' % who, fx['read_exc'])
            continue
        if fw.get('ann_hash') != fx.get('ann_hash') or fw.get('f_ann_hash') != fx.get('f_ann_hash'):
            F.add('WARN', area, name, '%s: same file, different k-NN ids' % who)
        if fw.get('range_hash') != fx.get('range_hash'):
            changed[group_of(name)].append(('range', 0))
        if 'score_bias' in fw and 'score_bias' in fx and abs(fw['score_bias'] - fx['score_bias']) > 1e-4:
            changed[group_of(name)].append(('score', fx['score_bias'] - fw['score_bias']))
    for g, items in sorted(changed.items()):
        n_range = sum(1 for k, _ in items if k == 'range')
        deltas = [d for k, d in items if k == 'score']
        what = '%s: ' % who + ', '.join(
            s for s in ['range results differ in %d cases' % n_range if n_range else '',
                        'returned scores move by %+.4f on average in %d cases' % (statistics.mean(deltas), len(deltas))
                        if deltas else ''] if s)
        F.add('CHANGED', area, g, what)


def cache_mismatches(file_rows, cache_rows):
    """Index served from the build cache vs the same build read from its file:
    {name: (kind, what, text)} for every case where they differ."""
    f, c = by_name(file_rows), by_name(cache_rows)
    bad = {}
    for name, fr in f.items():
        if fr.get('crash') or fr.get('build_exc') or fr.get('harness_exc'):
            continue
        cr = c.get(name) or {'crash': 'missing'}
        if cr.get('crash'):
            bad[name] = ('crash', 'cache run died: ' + cr['crash'], _crash_text(cr))
        elif cr.get('build_exc'):
            bad[name] = ('build_exc', 'build with write_index_cache throws', cr['build_exc'])
        elif cr.get('paths', {}).get('cache', {}).get('read_exc'):
            bad[name] = ('read_exc', 'reading from the cache throws', cr['paths']['cache']['read_exc'])
        else:
            pf, pc = fr.get('paths', {}).get('file', {}), cr.get('paths', {}).get('cache', {})
            diffs = [k for k in ('ann_hash', 'range_hash', 'f_ann_hash') if pf.get(k) != pc.get(k)]
            if fr.get('md5') != cr.get('md5'):
                diffs.append('file md5')
            if diffs:
                bad[name] = ('invariant', 'cached index differs from the file: ' + ', '.join(diffs), '')
    return bad


def _sig_key(rep, by_case=True):
    sig = rep.get('signature', rep['report'][0])
    return (rep['name'], rep.get('path', ''), sig) if by_case else (sig,)


def check_sanitized(F, area, rows, reports, base_rows, base_reports, by_case=True):
    """ASAN/UBSAN passes: crashes and sanitizer reports, plus the absolute invariants. `base_*` is
    the same pass on base, which tells pre-existing problems apart."""
    b = by_name(base_rows)
    for r in rows or []:
        name = r['name']
        br = b.get(name, {})
        if r.get('crash'):
            F.problem(area, 'crash', name, 'process died: ' + r['crash'], _crash_text(r),
                      on_base=bool(br.get('crash')))
            continue
        base_keys = {k for k, _, _ in invariants(br)} if br else set()
        for key, what, text in invariants(r):
            kind = 'read_exc' if key.endswith('_exc') else 'invariant'
            F.problem(area, kind, name, what, text, on_base=key in base_keys)
    on_base = {_sig_key(x, by_case) for x in base_reports or []}
    for rep in reports or []:
        where = ('%s read path: ' % rep['path']) if rep.get('path') and by_case else ''
        F.problem(area, 'sanitizer', rep['name'], where + rep.get('signature', rep['report'][0][:160]),
                  ' | '.join(rep['report']), on_base=_sig_key(rep, by_case) in on_base)


def check_ut(F, area, res, base):
    """Candidate unit tests; `base` is the same run on base (failures there are pre-existing)."""
    if res is None:
        return None
    base = base or {'failed': [], 'sanitizer': []}
    for t in res['failed']:
        F.problem(area, 'test', t, 'test failed', on_base=t in base['failed'])
    if res['exit'] != 0 and not res['failed'] and not res['sanitizer']:
        F.problem(area, 'test', '<binary>', 'test binary exited with %s' % res['exit'])
    on_base = {_sig_key(x) for x in base['sanitizer']}
    for rep in res['sanitizer']:
        F.problem(area, 'sanitizer', rep['name'], rep.get('signature', rep['report'][0][:160]),
                  ' | '.join(rep['report']), on_base=_sig_key(rep) in on_base)
    return {'tests': res['tests'], 'failed': len(res['failed']), 'sanitizer': len(res['sanitizer']),
            'exit': res['exit']}


# ---------------------------------------------------------------- datasets

def _side_rounds(rows):
    """{name: {side: [ {build, load, search{sweep}, range{rank}, score, crash} per round ]}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in rows:
        side, rnd = r['label'].split(':')
        slot = out[r['name']][side].setdefault(rnd, {'search': {}, 'range': {}})
        k = r['kind']
        if k == 'search':
            slot['search'][r['sweep']] = r
        elif k == 'range':
            slot['range'][r['rank']] = r
        else:
            slot[k] = r
    return {n: {s: [v[k] for k in sorted(v)] for s, v in sides.items()} for n, sides in out.items()}


def _vals(rounds, get):
    v = []
    for r in rounds:
        try:
            x = get(r)
        except (KeyError, TypeError):
            continue
        if x is not None:
            v.append(x)
    return v


def _spread(v):
    return (max(v) - min(v)) if len(v) > 1 else 0.0


def compare_datasets(F, rows, th, perf_can_fail):
    data = _side_rounds(rows or [])
    recall_rows, perf_rows = [], []
    for name in sorted(data):
        B, C = data[name].get('base', []), data[name].get('cand', [])
        area = 'dataset'
        if any('crash' in r for r in C):
            F.problem(area, 'crash', name, 'run died: ' + next(r['crash']['crash'] for r in C if 'crash' in r),
                      ' '.join(next(r['crash'].get('stderr_tail', []) for r in C if 'crash' in r)),
                      on_base=any('crash' in r for r in B))
            continue
        cexc = next((r['build']['build_exc'] for r in C if r.get('build', {}).get('build_exc')), '')
        if cexc:
            F.problem(area, 'build_exc', name, 'build throws', cexc,
                      on_base=any(r.get('build', {}).get('build_exc') for r in B))
            continue
        if not B or not C:
            continue
        # invariants
        for side_rounds, on_base in ((C, False),):
            for r in side_rounds:
                for sw, s in r['search'].items():
                    for k in ('bad_ids', 'dup_ids', 'unsorted'):
                        if s.get(k, 0) > 0:
                            base_bad = any(x['search'].get(sw, {}).get(k, 0) > 0 for x in B)
                            F.problem(area, 'invariant', name, 'search sweep %s: %s = %d' % (sw, k, s[k]),
                                      on_base=base_bad)
                for rk, s in r['range'].items():
                    for k in ('range_viol', 'bad_ids', 'unsorted'):
                        if s.get(k, 0) > 0:
                            base_bad = any(x['range'].get(rk, {}).get(k, 0) > 0 for x in B)
                            F.problem(area, 'invariant', name, 'range rank %s: %s = %d' % (rk, k, s[k]),
                                      on_base=base_bad)
        cfg = lambda rr: {k: rr[0].get('build', {}).get('probe', {}).get(k)
                          for k in ('chain', 'faiss_metric', 'qtype', 'pq_m', 'pq_nbits', 'nlist')}
        same_cfg = cfg(B) == cfg(C)
        if not same_cfg:
            F.add('CHANGED', area, name, 'built a different index; recall not compared', base=cfg(B), cand=cfg(C))
        # recall per sweep point
        for sw in sorted(set(B[0]['search']) & set(C[0]['search'])):
            bv = _vals(B, lambda r: r['search'][sw]['recall10'])
            cv = _vals(C, lambda r: r['search'][sw]['recall10'])
            mb, mc = statistics.mean(bv), statistics.mean(cv)
            noise = max(_spread(bv), _spread(cv))
            tol = max(th['recall_drop_min'], th['noise_factor'] * noise)
            recall_rows.append({'name': name, 'sweep': sw, 'base': mb, 'cand': mc, 'noise': noise})
            if not same_cfg:
                continue
            if mc < mb - tol:
                F.add('FAIL', area, name, 'recall@10 at %s %.4f -> %.4f (tolerance %.4f)' % (sw, mb, mc, tol))
            elif mc > mb + tol:
                F.add('IMPROVED', area, name, 'recall@10 at %s %.4f -> %.4f' % (sw, mb, mc))
        # range and scores
        for rk in sorted(set(B[0]['range']) & set(C[0]['range'])):
            for k in ('recall', 'prec'):
                bv = _vals(B, lambda r: r['range'][rk][k])
                cv = _vals(C, lambda r: r['range'][rk][k])
                mb, mc = statistics.mean(bv), statistics.mean(cv)
                tol = max(th['range_drop_min'], th['noise_factor'] * max(_spread(bv), _spread(cv)))
                recall_rows.append({'name': name, 'sweep': 'range@%s %s' % (rk, k), 'base': mb, 'cand': mc,
                                    'noise': max(_spread(bv), _spread(cv))})
                if same_cfg and mc < mb - tol:
                    F.add('WARN', area, name, 'range rank %s %s %.4f -> %.4f' % (rk, k, mb, mc))
                elif same_cfg and mc > mb + tol:
                    F.add('IMPROVED', area, name, 'range rank %s %s %.4f -> %.4f' % (rk, k, mb, mc))
        bs = _vals(B, lambda r: r['score']['abs'])
        cs = _vals(C, lambda r: r['score']['abs'])
        if bs and cs:
            recall_rows.append({'name': name, 'sweep': 'score |err|', 'base': statistics.mean(bs),
                                'cand': statistics.mean(cs), 'noise': 0})
            rise = max(th['score_abs_rise'], th['score_abs_rel'] * statistics.mean(bs))
            if same_cfg and statistics.mean(cs) > statistics.mean(bs) + rise:
                F.add('WARN', area, name, 'mean |score error| %.4f -> %.4f' % (statistics.mean(bs), statistics.mean(cs)))
        # performance
        perf_rows.extend(_compare_perf(F, name, B, C, th, perf_can_fail))
    return recall_rows, perf_rows


# (label, getter, kind) kind: mem = deterministic size, time = lower is better, rate = higher is better
PERF_METRICS = [
    ('build_s', lambda r: r['build']['build_s'], 'time'),
    ('build_cpu_s', lambda r: r['build']['cpu_s'], 'time'),
    ('peak_rss_mb', lambda r: r['build']['peak_rss_mb'], 'mem'),
    ('acct_peak_mb', lambda r: r['build'].get('acct_peak_mb'), 'mem'),
    ('file_mb', lambda r: r['build']['file_mb'], 'mem'),
    ('load_s', lambda r: r['load']['load_s'], 'time'),
]


def _compare_perf(F, name, B, C, th, can_fail):
    """Sizes are deterministic: +-2% counts. Times and rates move with the machine, so a change
    counts only when every candidate round is on the same side of every base round and the median
    moved by more than the threshold and by more than noise_factor x the spread of either side;
    p99 latency gets p99_factor x the threshold."""
    rows = []
    metrics = list(PERF_METRICS)
    for sw in sorted(set(B[0]['search']) & set(C[0]['search'])):
        metrics += [('qps1@%s' % sw, lambda r, sw=sw: r['search'][sw]['qps1'], 'rate'),
                    ('qps_threads@%s' % sw, lambda r, sw=sw: r['search'][sw]['qps_threads'], 'rate'),
                    ('p99_us@%s' % sw, lambda r, sw=sw: r['search'][sw]['p99_us'], 'time')]
    for label, get, kind in metrics:
        bv, cv = _vals(B, get), _vals(C, get)
        if not bv or not cv:
            continue
        mb, mc = statistics.median(bv), statistics.median(cv)
        if mb <= 0:
            continue
        rel = (mc - mb) / mb
        noise = max(_spread(bv) / mb, _spread(cv) / max(mc, 1e-9))
        rows.append({'name': name, 'metric': label, 'base': mb, 'cand': mc, 'rel': rel, 'noise': noise})
        worse = rel if kind in ('time', 'mem') else -rel
        msg = '%s %.4g -> %.4g (%+.1f%%, noise %.1f%%)' % (label, mb, mc, 100 * rel, 100 * noise)
        if kind == 'mem':
            if mb < 16:  # a few MB: allocator noise
                continue
            if worse > th['memory_rise']:
                F.add('FAIL' if can_fail else 'WARN', 'perf', name, msg)
            elif worse < -th['memory_rise']:
                F.add('IMPROVED', 'perf', name, msg)
            continue
        apart = max(cv) < min(bv) or min(cv) > max(bv)
        if not apart:
            continue
        factor = th['p99_factor'] if label.startswith('p99') else 1.0
        bar = lambda t: max(t * factor, th['noise_factor'] * noise)
        if can_fail and worse > bar(th['time_fail']):
            F.add('FAIL', 'perf', name, msg)
        elif worse > bar(th['time_warn']):
            F.add('WARN', 'perf', name, msg)
        elif worse < -bar(th['time_warn']):
            F.add('IMPROVED', 'perf', name, msg)
    return rows


# ---------------------------------------------------------------- whole run

def compare_run(run_dir, tiers, known):
    raw = os.path.join(run_dir, 'raw')
    with open(os.path.join(run_dir, 'env.json')) as f:
        env = json.load(f)
    th = dict(tiers['thresholds'], **tiers['tiers'][env['tier']].get('thresholds', {}))
    F = Findings(known)
    m = lambda p: load_jsonl(os.path.join(raw, 'matrix_%s.jsonl' % p))
    s = lambda p: load_jsonl(os.path.join(raw, 'matrix_%s.sanitizer.jsonl' % p))
    out = {'env': env, 'matrix': {}, 'ut': {}, 'passes': {}}
    for p in ('base', 'cand', 'x_base_reads_cand', 'x_cand_reads_base', 'base_omp4', 'cand_omp4', 'base_cache',
              'cand_cache', 'base_asan', 'asan', 'base_asan_omp4', 'asan_omp4', 'asan_concurrent'):
        rows = m(p)
        if rows is not None:
            out['passes'][p] = {'cases': len(rows), 'crashes': sum(1 for r in rows if r.get('crash'))}
    if m('base') is not None and m('cand') is not None:
        out['matrix']['omp1'] = compare_matrix(F, 'matrix', m('base'), m('cand'), th)
    if m('base_omp4') is not None and m('cand_omp4') is not None:
        out['matrix']['omp4'] = compare_matrix(F, 'matrix-omp4', m('base_omp4'), m('cand_omp4'), th,
                                               per_case_quality=False)
    if m('x_base_reads_cand') is not None:
        compare_cross(F, 'cross-read', m('cand'), m('x_base_reads_cand'), 'base reads candidate files')
    if m('x_cand_reads_base') is not None:
        compare_cross(F, 'cross-read', m('base'), m('x_cand_reads_base'), 'candidate reads base files')
    if m('cand_cache') is not None:
        base_bad = cache_mismatches(m('base'), m('base_cache')) if m('base_cache') is not None else {}
        for name, (kind, what, text) in sorted(cache_mismatches(m('cand'), m('cand_cache')).items()):
            F.problem('cache', kind, name, what, text, on_base=name in base_bad)
    for p in ('asan', 'asan_omp4'):
        if m(p) is not None:
            check_sanitized(F, 'matrix-' + p.replace('_', '-'), m(p), s(p), m('base_' + p), s('base_' + p))
    if m('asan_concurrent') is not None:
        # Interleaved builders: a report cannot be pinned to one case, so match base by signature
        # alone, against the base sanitizer passes over the same cases.
        check_sanitized(F, 'matrix-asan-concurrent', m('asan_concurrent'), s('asan_concurrent'), m('base_asan'),
                        (s('base_asan') or []) + (s('base_asan_omp4') or []), by_case=False)

    def ut(name):
        path = os.path.join(raw, name)
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return json.load(f)
    for flavor in ('rel', 'asan'):
        if ut('ut_%s.json' % flavor) is not None:
            out['ut'][flavor] = check_ut(F, 'ut' if flavor == 'rel' else 'ut-asan', ut('ut_%s.json' % flavor),
                                         ut('ut_base_%s.json' % flavor))
    ds = load_jsonl(os.path.join(raw, 'datasets.jsonl'))
    out['recall'], out['perf'] = compare_datasets(F, ds, th, env.get('perf_can_fail', False))
    out['findings'] = F.items
    out['verdict'] = F.verdict()
    for w in env.get('warnings', []):
        F.add('WARN', 'env', '-', w)
    out['verdict'] = F.verdict()
    return out
