"""Isolated, untraced ABBA and BAAB against production and diagnostic controls."""
import csv
import json
from pathlib import Path
import tempfile

from cases import panel, SMALL
from matched_functions import read
import run
from screen import configure, invoke
from summary_replan import save, wall


def digest(mode, ref):
    if mode == 'active':
        return ref['active_sha']
    if mode in ('unbudgeted', 'price') and int(ref[mode]):
        return ref['sha']
    return ref['base_sha']


def block(control, trial, r, m, ref, order, tmp):
    a, b = digest(control, ref), digest(trial, ref)
    ns, rss = {'A': [], 'B': []}, {'A': [], 'B': []}
    for arm in order:
        health = run.health()
        assert not health['swap'] and health['available'] >= 8*2**30
        result = invoke(control if arm == 'A' else trial, m, r['key'], tmp,
                        known=a if arm == 'A' else b)
        ns[arm].append(result['ns'])
        rss[arm].append(result['rss'])
    return dict(control=control, trial=trial, image=r['image'], family=m['family'],
                q=int(ref['q']), area=int(ref['area']), order=order,
                a1_ns=ns['A'][0], b1_ns=ns['B'][0], b2_ns=ns['B'][1], a2_ns=ns['A'][1],
                a_peak_kib=max(rss['A']), b_peak_kib=max(rss['B']), a_sha=a, b_sha=b)


def samples(tmp):
    refs = read('screen.csv')
    assert len(refs) == 151
    for control, trial in [('optimized', 'active'), ('disabled', 'active'),
                           ('disabled', 'unbudgeted'), ('disabled', 'price'), ('p1', 'active')]:
        for r, m, screen, area, q in panel():
            if not screen:
                continue
            ref = refs['balanced', r['image'], str(q)]
            if control == 'p1':
                if q != 85:
                    continue
            elif not (int(ref['eligible']) or (control == 'optimized' and q == 85)):
                continue
            for order in ('ABBA', 'BAAB'):
                yield block(control, trial, r, m, ref, order, tmp)
        print(control, trial, 'complete', flush=True)


def summarize(data):
    groups = []
    pairs = sorted({(r['control'], r['trial']) for r in data})
    for a, b in pairs:
        label = b + '_vs_' + a
        rows = [r for r in data if r['control'] == a and r['trial'] == b]
        small = [r for r in rows if r['area'] < SMALL]
        if a != 'disabled':
            groups.append(wall(label + '_Q85', [r for r in rows if r['q'] == 85]))
        if a != 'p1':
            assert len(small) == 108
            groups.append(wall(label + '_eligible', small))
            for q in (75, 85, 90):
                groups.append(wall(label + '_small_' + str(q), [r for r in small if r['q'] == q]))
    save('wall', groups)


if __name__ == '__main__':
    configure()
    assert run.host()['binaries'] == json.loads(Path('eval.host').read_text())['binaries']
    data = []
    with tempfile.TemporaryDirectory(dir='.') as tmp, open('paired.csv', 'x') as f:
        for i, row in enumerate(samples(Path(tmp))):
            if not i:
                w = csv.DictWriter(f, list(row), lineterminator='\n')
                w.writeheader()
            w.writerow(row)
            f.flush()
            data.append(row)
    assert len(data) == 488
    summarize(data)
