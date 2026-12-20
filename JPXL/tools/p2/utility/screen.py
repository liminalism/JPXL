"""Independent inference check, full verification and same-host counterfactuals."""
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from analyze import unpack
from cases import SMALL, P1, encode
from check_gate import CONTROL, GATE
from matched_functions import read
from screen_select import choice
from train_gate import forecast
from utility import TARGETS, inputs
from verify_replan import cases, navigation
import run

MODEL = '9931326f85c6a84bc6cd07391acb52874a13fc678e96d4772ab58722caf9b02f'
FIELDS = ('bytes_pct', 'score_delta', 'saved_ms', 'collection_ms', 'net_ms', 'risk')


def configure():
    run.check()
    assert not any(k.startswith(('JPXL_', 'P2_')) for k in os.environ)
    assert run.sha('optimized') == CONTROL and run.sha('gate.json') == GATE
    assert run.sha('final.json') == MODEL and run.sha('p1') == P1
    run.PINS.update(optimized=CONTROL, pilot10=run.sha('pilot10'), p1=P1)
    assert run.host()['host'] == json.loads(Path('training.host').read_text())['host']


def invoke(mode, m, key, tmp, **options):
    for name in ('P2_AUDIT', 'P2_DIST', 'P2_UNBUDGETED', 'P2_PRICE'):
        os.environ.pop(name, None)
    if mode not in ('optimized', 'p1', 'disabled'):
        os.environ['P2_DIST'] = '1'
        if mode != 'active':
            os.environ['P2_' + mode.upper()] = '1'
    binary = mode if mode in ('optimized', 'p1') else 'pilot10'
    result = encode(binary, m, key, tmp, **options)
    if options.get('trace'):
        result['trace'] = json.loads(result['trace'])
    return result


def audit(model, gate, old, m, area, r, tmp):
    d = choice('balanced', gate, m, old)
    assert d['observe']
    result = invoke('audit', m, r['key'], tmp, trace=True,
                    known=None if d['safe'] else r['stream'])
    payload = {k: json.loads(line[len(k)+1:])
               for line in result['log'].splitlines() for k in ('forecast', 'inputs')
               if line.startswith(k+' ')}
    f = payload['inputs']
    *values, take, support, step = payload['forecast']
    assert support == d['safe'] and abs(step-d['proposal']) < 1e-7
    assert len(f) == 35 and len(values) == len(FIELDS)
    p = forecast(model, inputs(area, f, step))
    np.testing.assert_allclose(values, [p[k] for k in FIELDS], atol=1e-8, rtol=1e-8)
    assert take == bool(support and p['admit'])
    assert result['stream'] == (old['sha'] if support else r['stream'])
    p.pop('admit')
    return result, p, int(take), int(support), d['correct'], step


def verify(item, tmp, model, gate, previous):
    r, m, screen = item
    area = m['width'] * m['height']
    base = invoke('optimized', m, r['key'], tmp, trace=True)
    assert base['stream'] == r['stream']
    a = unpack(base, m)
    q = a['q']
    eligible = screen and area < SMALL and q in TARGETS
    collect = eligible and q in model['enabled']
    p = dict.fromkeys(FIELDS)
    unbudgeted = supported = price = step = 0
    candidate = base
    if eligible:
        old = previous['balanced', r['image'], str(q)]
        result, p, unbudgeted, supported, price, step = audit(
            model, gate, old, m, area, r, tmp)
        if supported:
            candidate = result
    b = unpack(candidate, m)
    correct = int(collect and unbudgeted)
    chosen = candidate if correct else base
    pilot = invoke('active', m, r['key'], tmp, trace=True, known=chosen['stream'])
    assert navigation(pilot) == navigation(chosen)
    assert a['internal'] >= q and b['internal'] >= q
    selected = [line.split() for line in pilot['log'].splitlines() if line.startswith('select ')]
    assert len(selected) == int(collect), (r['image'], q, selected, collect)
    if selected:
        assert abs(float(selected[0][3]) - step * correct) < 1e-7
    return dict(effort=a['effort'], image=r['image'], family=m['family'], q=q, area=area,
                screen=int(screen), december=int(q == 95 and r['image'] in run.B8),
                eligible=int(eligible), collect=int(collect), supported=supported,
                price=price, unbudgeted=unbudgeted, correct=correct, step=step, **p,
                base_size=a['size'], size=b['size'], fresh=a['independent'], score=b['independent'],
                base_internal=a['internal'], internal=b['internal'],
                base_full=a['full'], full=b['full'], base_one=a['one'], one=b['one'],
                base_sha=base['stream'], sha=candidate['stream'], active_sha=pilot['stream'],
                base_djxl=base['oracle'], djxl=candidate['oracle'])


if __name__ == '__main__':
    configure()
    model = json.loads(Path('final.json').read_text())
    gate = json.loads(Path('gate.json').read_text())['balanced']
    previous = read('prev/post.csv')
    items = sorted(cases(), key=lambda t: t[1]['width'] * t[1]['height'])
    assert len(items) == 151
    host = Path('eval.host')
    if host.exists():
        assert run.host()['binaries'] == json.loads(host.read_text())['binaries']
    else:
        host.write_text(json.dumps(run.host()))
    path = Path('screen.csv')
    rows = read(path) if path.exists() else {}
    with path.open('a') as f, tempfile.TemporaryDirectory(dir='.') as tmp:
        for i, item in enumerate(items):
            if i < len(rows):
                r = item[0]
                _, e, q = r['key'].split('-')
                assert rows[e, r['image'], q]['base_sha'] == r['stream']
                continue
            row = verify(item, Path(tmp), model, gate, previous)
            if i == len(rows):
                w = csv.DictWriter(f, list(row), lineterminator='\n')
                if not i:
                    w.writeheader()
            w.writerow(row)
            f.flush()
            if (i+1) % 30 == 0:
                print(i+1, flush=True)
    assert len(read(path)) == 151
    print('verified screen')
