"""Derive acceptance tables from P0 and P1 captures on a high-memory Colab VM."""
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

import run
from compare import CELLS, read
from diagnose import table
from paired import median_ci
from summarize import bd
from timing import primary, tail


def rate():
    rows = {r['name']: r for r in run.rows()}
    old = {(r['image'], r['key']): r for r in read('p0.jsonl')}
    results = []
    points = defaultdict(list)
    reference = defaultdict(list)
    for r in read('verify.jsonl'):
        i, k = r['image'], r['key']
        base = old[i, k]
        for field in ('size', 'cap', 'stream', 'oracle', 'self', 'metrics'):
            assert r[field] == base[field]
        assert r['oxide'] and r['size'] <= r['cap']
        score = r['metrics']['ssimulacra2']
        points[i].append((r['size'], score))
        reference[i].append((base['size'], base['metrics']['ssimulacra2']))
        controller = re.search(r'status=(\w+).*fresh_rescues=(\d+)', r['log'])
        results.append(dict(image=i, key=k, family=rows[i]['family'], split=rows[i]['split'],
                            category=rows[i]['class'], cap=r['cap'], size=r['size'],
                            miss=r['cap']-r['size'] > max(8, int(.02*r['cap'])),
                            underfill=1-r['size']/r['cap'], status=controller[1],
                            rescue=int(controller[2]), ssim2=score,
                            butteraugli=r['metrics']['butteraugli'],
                            p3=r['metrics']['butteraugli_pnorm3'], sha256=r['stream']))
    assert len({(r['image'], r['key']) for r in results}) == len(results) == 819
    table('grid', results)
    curves = []
    for i, p in points.items():
        assert len(p) == 7
        cj = [(r['size'], r['metrics']['ssimulacra2']) for (n, k), r in old.items()
              if n == i and k.startswith('c-7-') and r['ok']]
        delta, interval = bd(p, reference[i])
        vs_cj, _ = bd(p, cj)
        curves.append(dict(image=i, family=rows[i]['family'], split=rows[i]['split'],
                           category=rows[i]['class'], vs_p0=delta, vs_cjxl_e7=vs_cj, support=str(interval)))
    table('bd', curves)
    for field in ('split', 'category'):
        for group in sorted({r[field] for r in results} | {'all'}):
            subset = [r for r in results if group == 'all' or r[field] == group]
            rates = defaultdict(list)
            for r in curves:
                if (group == 'all' or r[field] == group) and r['vs_p0'] is not None:
                    rates[r['family']].append(r['vs_p0'])
            print(group, len(subset), sum(r['miss'] for r in subset),
                  round(100*np.percentile([r['underfill'] for r in subset], 95), 5),
                  sum(r['rescue'] for r in subset), len(rates),
                  np.median([np.median(x) for x in rates.values()]) if rates else None)
    compared = defaultdict(list)
    for r in curves:
        if r['vs_cjxl_e7'] is not None:
            compared[r['family']].append(r['vs_cjxl_e7'])
    print('vs cjxl', len(compared), np.median([np.median(v) for v in compared.values()]))
    controls = list(read('control.jsonl'))
    assert len(controls) == 27 and all(c['stream'] == old[c['image'], c['key']]['stream'] for c in controls)
    table('controls', controls)
    table('edges', [dict(floor='', size='', stream='') | r for r in read('edges.jsonl')])


def timing():
    rng = np.random.default_rng(42)
    trace = {(r['image'], r['key']): r for r in read('p0trace.jsonl')}
    data = defaultdict(list)
    for host in ('timesA', 'timesB'):
        meta = json.loads(Path(host+'.host').read_text())
        for r in read(host+'.jsonl'):
            key = (r['image'], r['key'])
            assert primary(*key) == (host == 'timesA')
            assert r['build'] == meta['binaries'][r['binary']]
            assert r['stream'] == trace[key]['stream']
            data[key].append(r)
    assert set(data) == set(CELLS)
    rows = []
    draws = []
    for (i, k), samples in sorted(data.items()):
        controls = [r for r in samples if r['block'] < 0]
        assert len(controls) == 6
        active = [r for r in samples if r['block'] >= 0]
        assert len(active) in (24, 48, 96)
        pairs = []
        for j in range(0, len(active), 2):
            pair = active[j:j+2]
            assert [r['pos'] for r in pair] == [j%4, j%4+1]
            assert all(r['block'] == j//4 for r in pair)
            ab = sorted(pair, key=lambda r: r['binary'])
            assert [r['binary'] for r in ab] == ['jp', 'memo']
            pairs.append([r['ns']/1e9 for r in ab])
        values = np.array(pairs)
        blocks = values.reshape(-1, 2, 2)
        indices = rng.integers(0, len(blocks), size=(2000, len(blocks)))
        draws.append(np.median(blocks[indices], axis=(1, 2)))
        lo, mid, hi = median_ci(values[:, 1]/values[:, 0])
        precise = (hi-lo)/2 <= .05*mid
        assert precise or len(pairs) == 48
        row = dict(image=i, key=k, host='A' if primary(i,k) else 'B', tail=tail(i,k),
                   control='fresh_rescues=0' in trace[i,k]['log'] and 'status=InsideBand' in trace[i,k]['log'],
                   pairs=len(pairs), low=lo, ratio=mid, high=hi, precise=precise,
                   available_gib=min(r['health']['available'] for r in active)/2**30,
                   max_load=max(r['health']['load'][0] for r in active),
                   max_swap=max(r['health']['swap'] for r in active))
        src = next(x for x in run.rows() if x['name'] == i)
        for j, name in enumerate(('jp', 'memo')):
            v = values[:, j]
            m = float(np.median(v))
            row.update({name+'_s': m, name+'_min_s': min(v), name+'_mad_s': np.median(abs(v-m)),
                        name+'_mp_s': src['width']*src['height']/1e6/m,
                        name+'_rss_kib': max(r['rss'] for r in active if r['binary'] == name)})
        rows.append(row)
    table('timing', rows)
    obs = np.array([[r['jp_s'], r['memo_s']] for r in rows])
    sims = np.stack(draws, axis=1)
    print('pairs, imprecise', sum(r['pairs'] for r in rows), [(r['image'],r['key']) for r in rows if not r['precise']])
    ctrl = [r['ratio'] for r in rows if r['control']]
    print('nonrescued', len(ctrl), np.median(ctrl))
    for name, mask, stat in [('five', [r['tail'] for r in rows], np.sum),
                              ('p95', [True]*63, lambda x, axis: np.percentile(x, 95, axis=axis)),
                              ('rescues', [not r['control'] for r in rows], np.sum),
                              ('all', [True]*63, np.sum)]:
        a, b = stat(obs[mask], axis=0)
        x, y = stat(sims[:, mask], axis=1).T
        print(name, a, b, 1-b/a, np.percentile(1-y/x, [2.5, 97.5]))
    print('five', [(r['image'],r['key'],r['jp_s'],r['memo_s']) for r in rows if r['tail']])


if __name__ == '__main__':
    run.check()
    rate()
    timing()
