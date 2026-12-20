"""Pair full-price production and diagnostic controls with the 12.8% pilot."""
import csv
import json
import os
from pathlib import Path
import tempfile

from cases import P1, SMALL, encode, panel
from check_gate import configure
from matched_functions import read
import run
from summary_replan import wall, save

configure()
assert run.sha('p1') == P1
run.PINS['p1'] = P1
host = json.loads(Path('host9.json').read_text())
assert run.host()['host'] == host['host']
assert all(run.sha(k) == v for k, v in host['binaries'].items())
outcomes = read('score9.csv')
assert len(outcomes) == 151


def block(control, r, m, q, area, order, ref, tmp):
    times = {'A': [], 'B': []}
    peaks = {'A': [], 'B': []}
    for side in order:
        status = run.health()
        assert not status['swap'] and status['available'] >= 8*2**30
        if side == 'B':
            os.environ['P2_DIST'] = '1'
            binary, digest = 'pilot9', ref['sha']
        else:
            os.environ.pop('P2_DIST', None)
            binary = 'pilot9' if control == 'disabled' else control
            digest = ref['base_sha']
        result = encode(binary, m, r['key'], tmp, known=digest)
        times[side].append(result['ns'])
        peaks[side].append(result['rss'])
    a, b = times['A'], times['B']
    return dict(control=control, image=r['image'], family=m['family'], area=area, q=q,
                correct=int(ref['correct']), order=order,
                a1_ns=a[0], b1_ns=b[0], b2_ns=b[1], a2_ns=a[1],
                a_peak_kib=max(peaks['A']), b_peak_kib=max(peaks['B']),
                a_sha=ref['base_sha'], b_sha=ref['sha'])


def samples(tmp):
    for control in ('optimized', 'disabled', 'p1'):
        for r, m, screen, area, q in panel():
            if not screen:
                continue
            ref = outcomes['balanced', r['image'], str(q)]
            active = bool(int(ref['observe']))
            if control == 'p1' and q != 85:
                continue
            if control != 'p1' and not (active or (control == 'optimized' and q == 85)):
                continue
            for order in ('ABBA', 'BAAB'):
                yield block(control, r, m, q, area, order, ref, tmp)
        print('finished', control, flush=True)


def summarize(data):
    groups = []
    for control in ('optimized', 'disabled', 'p1'):
        rows = [r for r in data if r['control'] == control]
        active = [r for r in rows if r['area'] < SMALL]
        if control != 'disabled':
            groups.append(wall(control+'_q85', [r for r in rows if r['q'] == 85]))
        if control != 'p1':
            assert len(active) == 108
            groups.append(wall(control+'_eligible', active))
            for q in (75, 85, 90):
                groups.append(wall(control+'_small_'+str(q), [r for r in active if r['q'] == q]))
            for change, name in ((1, '_changed'), (0, '_retained')):
                subset = [r for r in active if r['correct'] == change]
                if subset:
                    groups.append(wall(control+name, subset))
    save('wall9', groups)


samples9 = []
with tempfile.TemporaryDirectory(dir='.') as tmp, open('paired9.csv', 'x') as f:
    for i, row in enumerate(samples(Path(tmp))):
        if i == 0:
            writer = csv.DictWriter(f, list(row), lineterminator='\n')
            writer.writeheader()
        writer.writerow(row)
        f.flush()
        samples9.append(row)
assert len(samples9) == 272
summarize(samples9)
