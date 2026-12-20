"""Run on the disjoint P2 screen. Assert each choice and its exact output."""
import csv
import json
import math
import os
from pathlib import Path
import tempfile

from analyze import unpack
from capture import configure
import run
from train import split


def choice(e, model, m, old):
    q = int(old['q'])
    band = model['bands'][str(q)]
    large = int(m['width'] * m['height'] >= 512**2)
    cost = model['costs'][large]['share']
    step = float(old['step'])
    proposed = step != 0
    sign = int(step > 0)
    side = band['sides'][sign]
    eligible = proposed and side['safe']
    observe = any(s['safe'] and s['after'] > cost for s in band['sides'])
    estimate = math.log(100 - float(old['sigma']))
    cap = min(2.5, max(1., (.12 if e == 'fast' else .06) * (100 - q)))
    lo = math.log(100 - q - cap)
    hi = math.log(100 - q)
    samples = [estimate + err for err in band['errors']]
    p = sum(lo <= y <= hi for y in samples) / len(samples)
    confidence = sum((y > hi if sign else y < lo) for y in samples) / len(samples)
    gain = side['after'] - p
    return dict(observe=int(observe), proposal=step, share=cost, before=p, after=side['after'],
                confidence=confidence if proposed else 0., safe=int(eligible),
                no_cost=int(eligible and confidence >= .75 and gain > 0),
                no_uncertainty=int(eligible and side['after'] > cost),
                correct=int(eligible and confidence >= .75 and gain > cost))


def cases():
    models = json.loads(Path('gate.json').read_text())
    with open('prev/post.csv') as f:
        prev = {(r['effort'], r['image'], int(r['q'])): r for r in csv.DictReader(f)}
    assert len(prev) == 276
    for e in ('fast', 'balanced'):
        for r, m, screen in split(e):
            if not screen:
                continue
            base = unpack(r, m)
            old = prev[e, r['image'], base['q']]
            assert base['independent'] == float(old['base_score'])
            yield e, r, m, base, old, choice(e, models[e], m, old)


def check(e, r, m, base, old, d, tmp):
    changed = d['correct']
    # A retained P1 stream already has both decodes and an independent
    # score. Any new correction is decoded and scored again from scratch.
    out = run.run(m, r['key'], tmp, trace=True, known=None if changed else r['stream'])
    assert out['ok'], (r['image'], r['key'], d, out['log'][-450:])
    out['trace'] = json.loads(out['trace'])
    if not changed:
        out['metrics'] = r['metrics']
    trial = unpack(out, m)
    assert trial['internal'] >= base['q'] and not trial['routed']
    select = [l.split() for l in out['log'].splitlines() if l.startswith('select ')]
    assert len(select) == d['observe'], (r['key'], r['image'], select, d)
    us = 0
    if select:
        _, us, prediction, step = select[0]
        assert abs(float(prediction) - float(old['sigma'])) < 1e-6
        assert abs(float(step) - changed * d['proposal']) < 1e-7
    assert out['stream'] == (old['sha'] if changed else r['stream'])
    for key, field in [('internal','internal'), ('independent','score'), ('size','size'),
                       ('full','full'), ('first','first'), ('one','one')]:
        expected = float(old[field]) if changed else base[key]
        assert abs(trial[key] - expected) < 1e-6, (r['image'], field, trial[key], expected)
    return dict(effort=e, image=r['image'], family=m['family'], q=base['q'], **d,
                us=us, base_size=base['size'], size=trial['size'],
                base_score=base['independent'], score=trial['independent'],
                base_first=base['first'], first=trial['first'], internal=trial['internal'],
                base_one=base['one'], one=trial['one'], base_full=base['full'], full=trial['full'],
                prices=trial['prices'], rescue=trial['rescue'], sha=out['stream'])


if __name__ == '__main__':
    configure('selectpilot')
    os.environ['P2_DIST'] = '1'
    with open('select.csv','x') as f, tempfile.TemporaryDirectory(dir='.') as tmp:
        for i, case in enumerate(cases(), 1):
            row = check(*case, Path(tmp))
            if i == 1:
                writer = csv.DictWriter(f, list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if i % 46 == 0:
                print('screen', i, flush=True)
        assert i == 276
