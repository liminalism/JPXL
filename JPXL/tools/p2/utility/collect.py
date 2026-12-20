"""Counterfactual labels on fitting images only. No external score is cached."""
import csv
import json
import math
import os
from pathlib import Path
import tempfile

from analyze import unpack
from cases import SMALL, encode
from outcomes import fitting, records
import run


def training_cases():
    cases, _, x, _ = fitting('balanced')
    gate = json.loads(Path('old/gate.json').read_text())['balanced']['bands']
    outcomes = records('old/outcomes-balanced.jsonl')
    for (r, m), o, features in zip(cases, outcomes, x, strict=True):
        assert r['stream'] == o['base'] and m['split'] == 'development'
        q = int(r['trace']['requested_score'])
        if q not in (75, 85, 90) or m['width'] * m['height'] >= SMALL:
            continue
        side = gate[str(q)]['sides'][int(o['step'] > 0)]
        yield r, m, o, q, features, bool(o['step'] and side['safe'])


def select(arm, o):
    for name in ('P2_DIST', 'P2_LOG_LOSS', 'P2_FORCE'):
        os.environ.pop(name, None)
    if arm != 'A':
        os.environ['P2_DIST'] = '1'
        os.environ['P2_LOG_LOSS'] = str(math.log(100 - o['predicted']))
    if arm == 'C':
        os.environ['P2_FORCE'] = '1'


def score(case, tmp):
    r, m, o, q, _, supported = case
    row = dict(image=r['image'], family=m['family'], q=q, area=m['width'] * m['height'],
               proposal=o['step'], estimate=o['predicted'], supported=int(supported))
    for arm in ('A', 'C') if supported else ('A',):
        select(arm, o)
        result = encode('teacher', m, r['key'], tmp, trace=True)
        result['trace'] = json.loads(result['trace'])
        pair = unpack(result, m)
        expected = r if arm == 'A' else o
        assert pair['internal'] >= q and not pair['routed']
        assert pair['size'] == expected['size']
        assert pair['internal'] == expected['trace']['achieved_score']
        assert pair['full'] == expected['trace']['pixel_probes']
        if arm == 'A':
            assert result['stream'] == r['stream']
        else:
            step = next(l for l in result['log'].splitlines() if l.startswith('retarget '))
            assert abs(float(step.split()[4]) - o['step']) < 1e-7
        for k in ('size', 'internal', 'independent', 'full', 'hash'):
            row[arm + '_' + k] = pair[k]
        row[arm + '_djxl'] = result['oracle']
    return row


def measure(case, ref, tmp, i):
    r, m, o, _, _, supported = case
    row = dict(image=ref['image'], q=ref['q'], family=m['family'])
    orders = ('ABC', 'BCA', 'CAB') if supported else ('AB', 'BA')
    times = dict(A=[], B=[], C=[])
    for j in range(2):
        order = orders[(i + j) % len(orders)]
        row[f'order{j}'] = order + order[::-1]
        for arm in row[f'order{j}']:
            status = run.health()
            assert not status['swap'] and status['available'] >= 8*2**30
            select(arm, o)
            sha = ref['C_hash' if arm == 'C' else 'A_hash']
            out = encode('teacher', m, r['key'], tmp, known=sha)
            times[arm].append(out['ns'])
    for arm, ns in times.items():
        row.update({f'{arm}{j}': t for j, t in enumerate(ns)})
    return row


def collect(file, items, columns, identify, calculate):
    path = Path(file)
    done = []
    if path.exists():
        with path.open() as f:
            done = list(csv.DictReader(f))
        for item, row in zip(items, done):
            assert identify(item) == (row['image'], int(row['q']))
    with path.open('a') as f:
        writer = csv.DictWriter(f, columns, lineterminator='\n')
        if not done:
            writer.writeheader()
        for i, item in enumerate(items):
            if i >= len(done):
                row = calculate(item, i)
                writer.writerow(row)
                f.flush()
                done.append(row)
                if (i+1) % 28 == 0:
                    print(file, i+1, flush=True)
    assert len(done) == len(items)
    return done


if __name__ == '__main__':
    run.check()
    run.PINS['teacher'] = run.sha('teacher')
    assert not any(k.startswith(('JPXL_', 'P2_')) for k in os.environ)
    host = Path('training.host')
    if host.exists():
        assert json.loads(host.read_text())['host'] == run.host()['host']
    else:
        host.write_text(json.dumps(run.host()))
    items = list(training_cases())
    assert len(items) == 168 and sum(t[-1] for t in items) == 101
    fields = 'image family q area proposal estimate supported'.split()
    fields += [a+'_'+k for a in 'AC' for k in 'size internal independent full hash djxl'.split()]
    timing = 'image q family order0 order1'.split() + [a+str(j) for a in 'ABC' for j in range(4)]
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        rows = collect('labels.csv', items, fields, lambda t: (t[0]['image'], t[3]),
                       lambda t, i: score(t, Path(tmp)))
        collect('training_time.csv', items, timing, lambda t: (t[0]['image'], t[3]),
                lambda t, i: measure(t, rows[i], Path(tmp), i))
    print('training labels complete')
