"""Verify pilot decisions against the frozen predictor and fresh same-host scores."""
import csv
import json
import os
from pathlib import Path
import tempfile

from analyze import unpack
from cases import encode, SMALL
from matched_functions import read
import run
from screen_select import choice
from verify_replan import cases, navigation

CONTROL = '7d05fd479af0c9d2f9dba7334e34e569a9cd49c131c297497fab4bb49badecdf'
GATE = 'c5bc673048172010bcad8489bc43cb4c38a72b275b55aa8b41ab753a6bb2d44a'


def configure():
    run.check()
    assert not any(k.startswith(('JPXL_', 'P2_')) for k in os.environ)
    assert run.sha('gate.json') == GATE and run.sha('optimized') == CONTROL
    run.PINS.update(optimized=CONTROL, pilot9=run.sha('pilot9'))
    os.environ['P2_DIST'] = '1'


def verify(case, models, previous, proposals, tmp):
    r, m, screen = case
    base = encode('optimized', m, r['key'], tmp, trace=True)
    assert base['stream'] == r['stream']
    base['trace'] = json.loads(base['trace'])
    a = unpack(base, m)
    e, q, name = a['effort'], a['q'], a['image']
    assert a['internal'] >= q
    area = m['width'] * m['height']
    observe = correct = pooled = repriced = 0
    gain = before = after = confidence = step = safe = 0
    if screen:
        assert e == 'balanced' and not a['routed']
        old = proposals[e, name, str(q)]
        decision = choice(e, models[e], m, old)
        pooled = choice(e, previous[e], m, old)['correct']
        observe, correct = decision['observe'], decision['correct']
        assert not (area >= SMALL and (observe or correct))
        before, after = decision['before'], decision['after']
        step, safe = decision['proposal'], decision['safe']
        gain, confidence = after - before, decision['confidence']
        if area < SMALL:
            assert not pooled
            assert (safe and confidence >= .75 and gain > .12790672725275531) == correct
        repriced = correct if area < SMALL else pooled
    else:
        assert q == 95 and name in run.B8

    trial = encode('pilot9', m, r['key'], tmp, trace=True,
                   known=None if correct else base['stream'])
    trial['trace'] = json.loads(trial['trace'])
    diagnostic = [line.split() for line in trial['log'].splitlines()
                  if line.startswith('select ')]
    assert len(diagnostic) == observe, (name, q, observe)
    if observe:
        _, _, estimate, move = diagnostic[0]
        assert abs(float(estimate) - float(old['sigma'])) < 1e-6
        assert abs(float(move) - step*correct) < 1e-7
    if correct:
        assert trial['stream'] == old['sha']
    else:
        assert navigation(base) == navigation(trial)
        trial['metrics'] = base['metrics']
    b = unpack(trial, m)
    assert b['internal'] >= q
    if correct:
        assert int(old['full']) == b['full']
        assert abs(b['internal'] - float(old['internal'])) < 1e-6
    return dict(effort=e, image=name, family=m['family'], q=q, area=area,
                screen=int(screen), december=int(name in run.B8 and q == 95),
                old_pooled=pooled, price_only=repriced, observe=observe, correct=correct,
                step=step, safe=safe, confidence=confidence, gain=gain, before=before,
                after=after, base_size=a['size'], size=b['size'], fresh=a['independent'],
                score=b['independent'], base_internal=a['internal'], internal=b['internal'],
                base_one=a['one'], one=b['one'], base_full=a['full'], full=b['full'],
                base_first=a['first'], first=b['first'], base_prices=a['prices'],
                prices=b['prices'], base_sha=base['stream'], sha=trial['stream'],
                base_djxl=base['oracle'], djxl=trial.get('oracle', base['oracle']))


if __name__ == '__main__':
    configure()
    Path('host9.json').write_text(json.dumps(run.host()))
    models = json.loads(Path('gate.json').read_text())
    previous = json.loads(Path('old/gate.json').read_text())
    proposals = read('prev/post.csv')
    items = sorted(cases(), key=lambda x: x[1]['width'] * x[1]['height'])
    assert len(items) == 151
    with tempfile.TemporaryDirectory(dir='.') as tmp, open('score9.csv', 'x') as f:
        for i, case in enumerate(items):
            row = verify(case, models, previous, proposals, Path(tmp))
            if not i:
                w = csv.DictWriter(f, list(row), lineterminator='\n')
                w.writeheader()
            w.writerow(row)
            f.flush()
            if (i + 1) % 30 == 0:
                print(i + 1, flush=True)
    print('verified', len(items))
