"""Expands suite files into the case lines the driver reads.

A case name says everything about the case, e.g.
    hnsw-pq8x4.cos-ip.ids-null.f1000.once.n2000.gauss.d64
and its data seed is a hash of the name, so a case means the same thing in every run.
"""
import json
import os
import random
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SUITES = os.path.join(os.path.dirname(HERE), 'suites')


def load(name):
    with open(os.path.join(SUITES, name)) as f:
        return json.load(f)


def _divisor_at_most(dim, want):
    return max(m for m in range(1, min(dim, want) + 1) if dim % m == 0)


def config_name(c):
    p = c.get('params', {})
    if c['index'] == 'hnsw':
        if c['quant'] == 'pq':
            return 'hnsw-pq%dx%d' % (p['m_pq'], p['nbits_pq'])
        return 'hnsw-' + c['quant']
    if c['index'] == 'ivfpq':
        return 'ivfpq%d-m%dx%d' % (p['nlist'], p['M'], p['nbits'])
    return 'ivfsq%d-%d' % (p['nlist'], p['nbits'])


def metric_name(c):
    m = c['metric']
    if m != 'cos':
        return m
    return ('cosn' if c.get('normed') else 'cos') + ('-' + c['backend'] if c.get('backend') else '')


def fix_params(c):
    """PQ sub-quantizer counts must divide the dimension."""
    p = dict(c.get('params', {}))
    if c['index'] == 'hnsw' and c.get('quant') == 'pq':
        p['m_pq'] = _divisor_at_most(c['dim'], p['m_pq'])
    if c['index'] == 'ivfpq':
        p['M'] = _divisor_at_most(c['dim'], p['M'])
    c['params'] = p
    return c


def matrix_name(c):
    parts = [config_name(c), metric_name(c), c['ids'], 'f%d' % c['flush_rows'], c['flushes'],
             'n%d' % c['n'], c['data'], 'd%d' % c['dim']]
    if c['batch'] != 97:
        parts.append('b%d' % c['batch'])
    if not c['int8']:
        parts.append('noint8')
    if not c['acct']:
        parts.append('noacct')
    return '.'.join(parts)


def _finish(c):
    c = fix_params(c)
    c['name'] = matrix_name(c)
    c['seed'] = zlib.crc32(c['name'].encode()) & 0x7fffffff
    return c


def expand_matrix(spec=None):
    spec = spec or load('matrix.json')
    out, seen = [], set()

    def add(c):
        c = _finish(c)
        if c['name'] not in seen:
            seen.add(c['name'])
            out.append(c)

    base = spec['defaults']
    for cfg in spec['configs']:
        for met in spec['metrics']:
            add({**base, **cfg, **met})
            for axis, values in spec['axes'].items():
                for v in values:
                    add({**base, **cfg, **met, axis: v})
    rng = random.Random(spec['random']['seed'])
    target = len(out) + spec['random']['count']
    while len(out) < target:
        c = {**base, **rng.choice(spec['configs']), **rng.choice(spec['metrics'])}
        for axis, values in spec['axes'].items():
            c[axis] = rng.choice([base[axis]] + values)
        if c['dim'] >= 768 and c['n'] > 2000:  # keep random cases small
            c['n'] = 2000
        add(c)
    return out


def dataset_cases(tiers, ds_name):
    """Index configs to run on one dataset, as driver cases."""
    ds = tiers['datasets'][ds_name]
    out = []
    for cfg in tiers['configs'][ds['configs']]:
        c = {**tiers['feed'], 'metric': ds['metric'], **cfg, 'dim': ds['dim'], 'n': ds['n'], 'data': ds_name}
        if c['metric'] != 'cos':
            c.pop('backend', None)
        c.setdefault('int8', True)
        c.setdefault('acct', True)
        name = '%s.%s.%s' % (ds_name, config_name(c), metric_name(c))
        if not c['int8']:
            name += '.noint8'
        c['name'] = name
        out.append(c)
    return out


if __name__ == '__main__':
    import sys
    what = sys.argv[1] if len(sys.argv) > 1 else 'matrix'
    if what == 'matrix':
        for c in expand_matrix():
            print(json.dumps(c))
    else:
        for c in dataset_cases(load('tiers.json'), what):
            print(json.dumps(c))
