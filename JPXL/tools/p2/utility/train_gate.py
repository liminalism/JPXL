"""Fit the final probability head without weighting misses by their depth."""
import json
from pathlib import Path

import numpy as np

from matched_functions import save
from utility import (HEADS, PENALTY, RISK, TARGETS, dataset, estimate, learn,
                     target_budget)
import run


def probability(x, misses):
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1e-8)
    z = np.column_stack((np.ones(len(x)), (x - center) / scale))
    # One half-weight hit and one half-weight miss at the feature mean.
    z = np.vstack((z, np.eye(1, z.shape[1])))
    y = np.append(misses, .5)
    penalty = np.diag([0.] + [PENALTY] * x.shape[1])
    w = np.zeros(z.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-(z @ w)))
        h = z.T @ (z * (p*(1-p))[:, None]) + penalty
        step = np.linalg.solve(h, z.T @ (p-y) + penalty @ w)
        w -= step
        if abs(step).max() < 1e-10:
            break
    assert abs(step).max() < 1e-8
    w[1:] /= scale
    w[0] -= center @ w[1:]
    return w.tolist()


def fit(rows):
    model = learn(rows)
    # The narrow area range gives an unstable negative slope. Charge
    # every observation, including a veto, at the pooled fitting mean.
    model['cost'] = [max(0., float(np.mean([r['collection'] for r in rows]))), 0.]
    actions = [r for r in rows if r['y'] is not None]
    x = np.array([r['x'] for r in actions])
    misses = np.array([r['y'][2] < 0 for r in actions])
    model['coefficients'][2] = probability(x, misses)
    return model


def forecast(model, x):
    p = estimate(model, x)
    p['risk'] = float(1 / (1 + np.exp(-p.pop('margin'))))
    p['admit'] = int(p['bytes_pct'] <= 0 and p['score_delta'] >= 0
                     and p['risk'] <= RISK and p['net_ms'] > 0)
    return p


def crossfit(rows):
    for family in sorted({r['family'] for r in rows}):
        model = fit([r for r in rows if r['family'] != family])
        for r in rows:
            if r['family'] != family:
                continue
            p = forecast(model, r['x'])
            if r['y'] is None:
                p = {k: (v if k == 'collection_ms' else None) for k, v in p.items()}
                p['admit'] = 0
            actual = r['y'] or [None] * len(HEADS)
            yield dict(image=r['image'], family=family, q=r['q'], **p,
                       measured_collection_ms=r['collection'],
                       **{'actual_'+k: v for k, v in zip(HEADS, actual)})


def export(model):
    enabled = [float(q) for q in model['enabled']]
    Path('parameters.rs').write_text(
        f"const ENABLED: &[f64] = &{enabled};\n"
        f"const COST: [f64; 2] = {model['cost']};\n"
        f"const LIMIT: f64 = {model['risk']};\n"
        f"const COEFFICIENTS: [[f64; 12]; 4] = {model['coefficients']};\n")


if __name__ == '__main__':
    run.check()
    assert run.host()['host'] == json.loads(Path('training.host').read_text())['host']
    rows = dataset()
    oof = list(crossfit(rows))
    budgets = [target_budget(oof, q) for q in TARGETS]
    save('crossfit.csv', oof)
    save('targets.csv', budgets)
    model = fit(rows)
    model.update(risk=RISK, enabled=[b['q'] for b in budgets if b['collect']])
    Path('final.json').write_text(json.dumps(model, allow_nan=False, sort_keys=True))
    export(model)
    print('model', run.sha('final.json'), run.sha('parameters.rs'))
    actions = [r for r in oof if r['actual_margin'] is not None]
    risk = np.array([r['risk'] for r in actions])
    misses = np.array([r['actual_margin'] < 0 for r in actions])
    print('actual, expected, Brier, base rate Brier', misses.sum(), risk.sum(),
          np.mean((risk - misses)**2), np.var(misses))
    print('cost and targets', model['cost'], model['enabled'])
