"""Separate the real run from decision replays. Replays do not estimate wall time."""
import csv
from collections import defaultdict

import numpy as np

import run
from summarize import bd


def read(path):
    with open(path) as f:
        data = list(csv.DictReader(f))
    rows = {(r['effort'],r['image'],r['q']): r for r in data}
    assert len(rows) == len(data) == 276
    return rows


def write(path, rows):
    with open(path, 'w') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def decision(r, arm):
    if arm == 'p1':
        return False
    if arm == 'post':
        return float(r['proposal']) != 0
    return bool(int(r[arm]))


def measure(e, keys, arm):
    cases = [new[k] for k in keys]
    selected = np.array([decision(r, arm) for r in cases])
    def base(field):
        return np.array([float(r['base_' + field]) for r in cases])
    def results(field):
        alternative = np.array([float(old[k][field]) for k in keys])
        return np.where(selected, alternative, base(field))
    size = results('size')
    score = results('score')
    q = np.array([int(k[2]) for k in keys])
    one = results('one')
    full = results('full')
    families = defaultdict(list)
    for image in sorted(set(k[1] for k in keys)):
        indices = [i for i,k in enumerate(keys) if k[1]==image]
        def curve(s, y):
            return [(int(s[i]), y[i]) for i in indices]
        delta, _ = bd(curve(size, score), curve(base('size'), base('score')))
        assert delta is not None and len(indices)==6
        families[cases[indices[0]]['family']].append(delta)
    shifts = [np.median(v) for v in families.values()]
    assert len(shifts)==22
    if arm == 'correct':
        for name in ['score','size','one','full']:
            np.testing.assert_allclose(results(name), [float(r[name]) for r in cases], atol=1e-6, rtol=0)
    return dict(effort=e, arm=arm, corrections=sum(selected), one=int(sum(one)),
                lost=sum(one<base('one')), gained=sum(one>base('one')),
                full=int(sum(full)), plans_min=int(sum(full)+sum(selected)),
                miss=sum(score<q), q95_miss=sum((score<q)&(q==95)),
                max_deficit=max(q-score), worst_delta=min(score-base('score')),
                loss_gt_one=sum(score-base('score') < -1),
                growth_gt_5pct=sum(size/base('size') > 1.05),
                median_size_ratio=np.median(size/base('size')),
                aggregate_size_ratio=sum(size)/sum(base('size')),
                max_size_ratio=max(size/base('size')), bd_pct=np.median(shifts),
                growing_families=sum(x>0 for x in shifts), shrinking_families=sum(x<0 for x in shifts))


run.check()
new, old = read('select.csv'), read('prev/post.csv')
assert new.keys()==old.keys()
summary = []
for effort in ['fast', 'balanced']:
    panel = [k for k in new if k[0]==effort]
    assert len(panel)==138
    for arm in ['p1','post','safe','no_cost','no_uncertainty','correct']:
        row = measure(effort, panel, arm)
        summary.append(row)
        print(effort,arm,*[row[k] for k in ['corrections','one','lost','gained','full','miss','loss_gt_one','growth_gt_5pct','bd_pct']])
    observed = sum(int(new[k]['observe']) for k in panel)
    changes = [new[k] for k in panel if new[k]['correct']=='1']
    print(effort, 'observed', observed, 'changes', len(changes))
    if changes:
        print('worst loss', min((float(r['score'])-float(r['base_score']), r['image'], r['q']) for r in changes))
        print('largest growth',max((float(r['size'])/float(r['base_size']), r['image'], r['q']) for r in changes))
write('decisions.csv',summary)
fields = ['effort','arm','corrections','one','lost','gained','full','plans_min']
write('probe-replay.csv',[{k:r[k] for k in fields} for r in summary])
