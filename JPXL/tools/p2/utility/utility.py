"""Predict the final verified outcome before discarding the initial plan."""
import json
from pathlib import Path

import numpy as np

from collect import training_cases
from matched_functions import save
from summary_replan import read
import run

TARGETS = (75, 85, 90)
PENALTY = 12.
HEADS = ('bytes_pct', 'score_delta', 'margin', 'saved_ms')
RISK = .05


def inputs(area, f, step):
    # Operating point, signed and absolute move, Y error and sparsity,
    # chroma sparsity and mean log area of the selected transforms.
    return [area / 65536., f[30], f[31], f[32], step, abs(step),
            f[6], f[19], f[22], f[21]+f[23], f[27]]


def ridge(x, y):
    center = x.mean(0)
    scale = np.maximum(x.std(0), 1.e-8)
    z = (x - center) / scale
    w = np.linalg.solve(z.T @ z + PENALTY*np.eye(x.shape[1]), z.T @ (y-y.mean(0)))
    w /= scale[:, None]
    return np.vstack((y.mean(0) - center @ w, w))


def elapsed(row, a, b):
    return float(np.median([(int(row[a+str(i)]) - int(row[b+str(i)])) / 1e6
                            for i in range(4)]))


def dataset():
    rows = []
    for case, r, times in zip(training_cases(), read('labels'), read('training_time'), strict=True):
        base, _, o, q, x, supported = case
        assert base['image'] == r['image'] == times['image']
        assert q == int(r['q']) == int(times['q'])
        assert r['family'] == times['family'] and int(r['supported']) == supported
        y = None
        if supported:
            y = [100 * (int(r['C_size'])/int(r['A_size']) - 1),
                 float(r['C_independent']) - float(r['A_independent']),
                 float(r['C_independent']) - q, elapsed(times, 'B', 'C')]
        rows.append(dict(image=r['image'], family=r['family'], q=q,
                         x=inputs(int(r['area']), x, o['step']),
                         collection=elapsed(times, 'B', 'A'), y=y))
    assert len(rows) == 168 and sum(r['y'] is not None for r in rows) == 101
    return rows


def learn(rows):
    # Collection is paid even on an abstention. Fit it to every request.
    x = np.array([[r['x'][0]] for r in rows])
    cost = np.array([[r['collection']] for r in rows])
    c = ridge(x, cost).ravel()
    actions = [r for r in rows if r['y'] is not None]
    w = ridge(np.array([r['x'] for r in actions]), np.array([r['y'] for r in actions]))
    return dict(cost=c.tolist(), coefficients=w.T.tolist())


def estimate(model, x):
    cost = max(0., model['cost'][0] + model['cost'][1] * x[0])
    y = np.asarray(model['coefficients']) @ np.array([1.] + x)
    return dict(zip(HEADS, map(float, y)), collection_ms=cost, net_ms=y[3] - cost)


def residuals(rows):
    # Exclude the entire predicted family, including its other two targets.
    margins = []
    for family in sorted({r['family'] for r in rows}):
        model = learn([r for r in rows if r['family'] != family])
        for r in rows:
            if r['family'] == family and r['y'] is not None:
                margins.append(r['y'][2] - estimate(model, r['x'])['margin'])
    return sorted(margins)


def decide(model, x):
    p = estimate(model, x)
    residual = model['residuals']
    p['risk'] = (1 + sum(v + p['margin'] < 0 for v in residual)) / (len(residual) + 1)
    p['admit'] = int(p['bytes_pct'] <= 0 and p['score_delta'] >= 0
                     and p['risk'] <= RISK and p['net_ms'] > 0)
    return p


def crossfit(rows):
    for family in sorted({r['family'] for r in rows}):
        train = [r for r in rows if r['family'] != family]
        model = learn(train)
        model['residuals'] = residuals(train)
        for r in rows:
            if r['family'] != family:
                continue
            p = decide(model, r['x'])
            if r['y'] is None:
                p = {k: (v if k == 'collection_ms' else None) for k, v in p.items()}
                p['admit'] = 0
            actual = r['y'] or [None] * len(HEADS)
            yield dict(image=r['image'], family=family, q=r['q'], **p,
                       measured_collection_ms=r['collection'],
                       **{'actual_'+k: v for k, v in zip(HEADS, actual)})


def target_budget(oof, q):
    cohort = [r for r in oof if r['q'] == q]
    assert len(cohort) == 56
    kept = [r for r in cohort if r['admit']]
    # Reprice out-of-family decisions against realized avoided work.
    saved = sum(r['actual_saved_ms'] for r in kept)
    charge = sum(r['collection_ms'] for r in cohort)
    net = saved - charge
    return dict(q=q, requests=len(cohort), actions=len(kept),
                saved_ms=saved, predicted_collection_ms=charge,
                measured_collection_ms=sum(r['measured_collection_ms'] for r in cohort),
                net_ms=net, collect=bool(kept and net > 0))


def summarize(oof):
    a = [r for r in oof if r['actual_saved_ms'] is not None]
    y = np.array([[r['actual_'+k] for k in HEADS] for r in a])
    pred = np.array([[r[k] for k in HEADS] for r in a])
    risk = np.array([r['risk'] for r in a])
    print('actions', len(a), 'admitted', sum(r['admit'] for r in a))
    print('MAE', np.mean(abs(y - pred), axis=0))
    print('misses actual expected Brier', sum(y[:, 2] < 0), sum(risk),
          np.mean((risk - (y[:, 2] < 0))**2))
    print('single guards', *(sum(b) for b in (
        pred[:, 0] <= 0, pred[:, 1] >= 0, risk <= RISK, [r['net_ms'] > 0 for r in a])))


if __name__ == '__main__':
    run.check()
    assert run.host()['host'] == json.loads(Path('training.host').read_text())['host']
    rows = dataset()
    oof = list(crossfit(rows))
    save('validation.csv', oof)
    summarize(oof)
    budgets = [target_budget(oof, q) for q in TARGETS]
    save('budget.csv', budgets)
    model = learn(rows)
    model.update(residuals=residuals(rows), risk=RISK,
                 enabled=[b['q'] for b in budgets if b['collect']])
    Path('model.json').write_text(json.dumps(model, allow_nan=False, sort_keys=True))
    print('cost', model['cost'], 'collect', model['enabled'], run.sha('model.json'))
