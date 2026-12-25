"""Renders the comparison as summary.md, summary.html and summary.json."""
import collections
import html
import json
import os
import re

from compare import LEVELS


def _fmt(v, nd=4):
    if isinstance(v, float):
        return ('%.' + str(nd) + 'g') % v if abs(v) >= 1e4 or (v and abs(v) < 1e-3) else ('%.' + str(nd) + 'f') % v
    return str(v)


def _table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for r in rows:
        out.append('| ' + ' | '.join(str(x).replace('|', '\\|') for x in r) + ' |')
    return out


def _grouped(items):
    """One row per area + message, with a count and example cases. In the matrix areas numbers are
    ignored when grouping (the first case's message is shown); dataset and perf rows stay per case."""
    g = collections.OrderedDict()
    for i in items:
        what = i['what']
        if i['area'].startswith(('matrix', 'cross', 'cache')):
            what = re.sub(r'\d+(\.\d+)?', '#', what)
        g.setdefault((i['area'], what, i.get('known', '')), []).append(i)
    rows = []
    for (area, _, known), its in g.items():
        names = sorted({x['name'] for x in its})
        ex = ', '.join('`%s`' % n for n in names[:3]) + (' …' if len(names) > 3 else '')
        first = its[0]
        what = first['what']
        if 'base' in first or 'cand' in first:
            what += ' (base %s → cand %s)' % (json.dumps(first.get('base'))[:100], json.dumps(first.get('cand'))[:100])
        detail = known or (first.get('detail') or '')[:240]
        rows.append((area, what, len(names), ex, detail))
    return rows


def render(res, path_md):
    env = res['env']
    b, c = env['base'], env['cand']
    counts = collections.Counter(i['level'] for i in res['findings'])
    L = ['# tenann bench: %s' % res['verdict'], '']
    L += _table(['', 'base', 'candidate'], [
        ['source', '`%s` %s' % (b['commit'], b['subject']), '`%s` %s%s' % (c['commit'], c['subject'],
                                                                         ' (with uncommitted changes)' if c['dirty'] else '')],
        ['tree', b['tree'], c['tree']],
        ['driver', ', '.join(env.get('driver_base', {}).get('features', [])) or '-',
         ', '.join(env.get('driver_cand', {}).get('features', [])) or '-'],
    ])
    L += ['', 'Third-party libraries of both: `%s`' % env.get('thirdparty', '?')]
    L += ['', 'Tier **%s** · started %s · %s min · %s · SIMD %s · load %s → %s' % (
        env['tier'], env['started'], env.get('minutes', '?'), env['host'], env.get('driver_cand', {}).get('simd', '?'),
        env.get('load_start', '?'), env.get('load_end', '?')), '']
    L += [' · '.join('%d %s' % (counts[l], l) for l in LEVELS if counts[l]) or 'no findings', '']

    for level, title in (('FAIL', 'Failures'), ('WARN', 'Warnings'), ('IMPROVED', 'Improvements'),
                         ('CHANGED', 'Changes (neither better nor worse)'), ('KNOWN', 'Known issues'),
                         ('PRE', 'Also on base (pre-existing)')):
        items = [i for i in res['findings'] if i['level'] == level]
        if not items:
            continue
        L += ['## %s (%d)' % (title, len(items)), '']
        L += _table(['area', 'what', 'cases', 'examples', 'detail'], _grouped(items))
        L += ['']

    if res.get('recall'):
        L += ['## Recall and scores on datasets', '',
              'Mean over rounds; noise = largest spread between rounds of one side.', '']
        L += _table(['config', 'point', 'base', 'cand', 'Δ', 'noise'],
                    [[r['name'], r['sweep'], _fmt(r['base']), _fmt(r['cand']), '%+.4f' % (r['cand'] - r['base']),
                      _fmt(r['noise'])] for r in res['recall']])
        L += ['']
    if res.get('perf'):
        L += ['## Performance on datasets', '', 'Median over rounds, base and candidate interleaved.', '']
        L += _table(['config', 'metric', 'base', 'cand', 'change', 'noise'],
                    [[r['name'], r['metric'], _fmt(r['base']), _fmt(r['cand']), '%+.1f%%' % (100 * r['rel']),
                      '%.1f%%' % (100 * r['noise'])] for r in res['perf']])
        L += ['']
    for k, table in res.get('matrix', {}).items():
        L += ['## Matrix by config (%s)' % k, '',
              'Quality columns: mean base → cand over cases where both built the same index.', '']
        rows = []
        for t in table:
            q = lambda key: '%.3f → %.3f' % t[key] if key in t else ''
            rows.append([t['group'], t.get('cases', 0), t.get('build_exc', 0), t.get('same_file', 0),
                         t.get('diff_file', 0), q('recall'), q('f_recall'), q('range_recall'), q('range_prec')])
        L += _table(['config metric', 'cases', 'build exc', 'same file', 'different file', 'recall@10',
                     'filtered recall', 'range recall', 'range precision'], rows)
        L += ['']
    if res.get('passes'):
        L += ['## Matrix passes', '']
        L += _table(['pass', 'cases', 'process deaths'],
                    [[p, v['cases'], v['crashes']] for p, v in res['passes'].items()])
        L += ['']
    if res.get('ut'):
        L += ['## Unit tests (candidate)', '']
        L += _table(['flavor', 'tests run', 'failed', 'sanitizer reports', 'exit'],
                    [[f, v['tests'], v['failed'], v['sanitizer'], v['exit']] for f, v in res['ut'].items() if v])
        L += ['']
    with open(path_md, 'w') as f:
        f.write('\n'.join(L))
    with open(os.path.splitext(path_md)[0] + '.html', 'w') as f:
        f.write(to_html(L, 'tenann bench: %s' % res['verdict']))
    with open(os.path.splitext(path_md)[0] + '.json', 'w') as f:
        json.dump(res, f, indent=1, default=str)


CSS = """
:root{--bg:#fbfbfa;--fg:#1d1f21;--mut:#5c6166;--line:#d9dcdf;--head:#eef0f2;--code:#f1f2f4;
--fail:#b3261e;--warn:#9a6700;--ok:#1a7f37}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#16181b;--fg:#e4e6e8;--mut:#9aa1a8;
--line:#33373c;--head:#1f2226;--code:#23272b;--fail:#ff8a80;--warn:#e3b341;--ok:#56d364}}
body{background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1400px;
padding:16px}
h1,h2{font-weight:600}h2{margin-top:28px;border-bottom:1px solid var(--line)}
.wrap{overflow-x:auto}table{border-collapse:collapse;font-size:12.5px}
th,td{border:1px solid var(--line);padding:3px 7px;vertical-align:top}th{background:var(--head);text-align:left}
code{background:var(--code);padding:0 3px;border-radius:3px;font:12px ui-monospace,monospace}
.FAIL{color:var(--fail)}.WARN{color:var(--warn)}.PASS{color:var(--ok)}p{color:var(--mut)}
"""


def _inline(t):
    t = html.escape(t)
    t = re.sub(r'`([^`]+)`', r'<code>\1</code>', t)
    return re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', t)


def to_html(lines, title):
    """The markdown this module writes (headings, paragraphs, pipe tables) as a standalone page."""
    out = ['<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" '
           'content="width=device-width,initial-scale=1"><title>%s</title><style>%s</style></head><body>'
           % (html.escape(title), CSS)]
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('# '):
            v = line[2:]
            verdict = v.split(': ')[-1]
            out.append('<h1>%s<span class="%s">%s</span></h1>' % (html.escape(v[:len(v) - len(verdict)]), verdict,
                                                                verdict))
        elif line.startswith('## '):
            out.append('<h2>%s</h2>' % _inline(line[3:]))
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append(lines[i])
                i += 1
            cells = lambda r: [c.strip().replace('\\|', '|') for c in re.split(r'(?<!\\)\|', r.strip())[1:-1]]
            out.append('<div class="wrap"><table><tr>%s</tr>' % ''.join('<th>%s</th>' % _inline(c) for c in cells(rows[0])))
            for r in rows[2:]:
                out.append('<tr>%s</tr>' % ''.join('<td>%s</td>' % _inline(c) for c in cells(r)))
            out.append('</table></div>')
            continue
        elif line.strip():
            out.append('<p>%s</p>' % _inline(line))
        i += 1
    out.append('</body></html>')
    return '\n'.join(out)
