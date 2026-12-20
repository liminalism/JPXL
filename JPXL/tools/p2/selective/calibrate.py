"""Freeze correction risk and plan cost with leave-family-out training outcomes."""
import csv
import json
from pathlib import Path

import numpy as np

import run
from outcomes import fitting, records


def probe_cost(cases, large):
    # P1 records integer milliseconds truncated toward zero. Use the
    # midpoint of each timing bin to avoid treating sub-ms plans as free.
    prices = [
        p for r, m in cases if (m['width'] * m['height'] >= 512**2) == large
        for p in r['trace']['probes']
        if p['kind'] == 'pixel' and p['structure'] == 'reuse'
    ]
    plan = sum(p['plan_ms'] + .5 for p in prices)
    score = sum(p['millis'] + .5 for p in prices)
    return dict(samples=len(prices), plan=plan, score=score,
                share=plan / (plan + score))


def arm(rows, finer):
    pairs = [(r, o) for r, o in rows if o['step'] and (o['step'] > 0) == finer]
    n = len(pairs)
    hits = sum(o['trace']['pixel_probes'] == 1 for r, o in pairs)
    saved = sum(r['trace']['pixel_probes'] - o['trace']['pixel_probes'] for r, o in pairs)
    losses = sum(o['trace']['achieved_score'] < r['trace']['achieved_score'] - 1
                 for r, o in pairs)
    growth = sum(o['size'] > 1.05 * r['size'] for r, o in pairs)
    # Development safeguards only. Independent scores are checked after freeze.
    safe = n >= 12 and losses <= .10 * n and growth <= .25 * n and saved > 0
    return dict(n=n, hits=hits, saved=saved, losses=losses, growth=growth,
                safe=safe, after=(hits + 1) / (n + 2))


def calibration(e, audit):
    cases, families, x, y = fitting(e)
    outcomes = list(records('outcomes-' + e + '.jsonl'))
    assert len(cases) == len(outcomes) == 378
    assert all(r['stream'] == o['base'] for (r, _), o in zip(cases, outcomes))
    costs = [probe_cost(cases, b) for b in [False, True]]
    weights = np.loadtxt('prev/weights-' + e).tolist()
    result = dict(costs=costs, weights=weights, bands={})
    for q in run.Q:
        rows = [(r, o) for (r, _), o in zip(cases, outcomes)
                if r['trace']['requested_score'] == q]
        assert len(rows) == 63
        errors = sorted(float(np.log(max(.1, 100 - r['trace']['probes'][0]['score']))
                              - np.log(max(.1, 100 - o['predicted']))) for r, o in rows)
        sides = [arm(rows, finer) for finer in (False, True)]
        result['bands'][str(q)] = dict(errors=errors, sides=sides)
        for sign, side in zip(('coarser', 'finer'), sides):
            audit.append(dict(effort=e, q=q, direction=sign, **side,
                              p25=errors[15], p50=errors[31], p75=errors[47],
                              small_share=costs[0]['share'], large_share=costs[1]['share']))
    return result


def rust(e, model):
    weights = model['weights']
    shares = [x['share'] for x in model['costs']]
    bands = []
    for q, row in model['bands'].items():
        sides = [s['after'] if s['safe'] else 0. for s in row['sides']]
        bands.append(f"Band {{ target: {q}.0, after: {sides}, errors: {row['errors']} }}")
    return f"static {e.upper()}: Model = Model {{ weights: {weights}, costs: {shares}, bands: [{','.join(bands)}] }};"


if __name__ == '__main__':
    run.check()
    audit = []
    models = {e: calibration(e, audit) for e in ('fast', 'balanced')}
    Path('gate.json').write_text(json.dumps(models, allow_nan=False))
    Path('frozen.rs').write_text('\n'.join(rust(e, model) for e, model in models.items()))
    with open('calibration.csv', 'w') as f:
        w = csv.DictWriter(f, list(audit[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(audit)
    for e, model in models.items():
        print(e, model['costs'])
        print([(r['q'], r['direction']) for r in audit if r['effort'] == e and r['safe']])
