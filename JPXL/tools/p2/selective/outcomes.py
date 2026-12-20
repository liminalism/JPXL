"""Measure actual correction outcomes on fitting families only, no timing claims."""
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import run
from capture import records, configure
from train import split, ridge


def fitting(e):
    cases = [(r, m) for r, m, screen in split(e) if not screen]
    features = list(records('prev/fit-' + e + '.jsonl'))
    assert len(cases) == len(features) == 378
    for (r, m), row in zip(cases, features):
        assert m['family'] == row['family']
        assert int(r['key'].split('-')[-1]) == row['q']
        assert r['trace']['probes'][0]['score'] == row['score']
        assert r['trace']['score_guard'] == 0
    families = np.array([f['family'] for f in features])
    assert len(np.unique(families)) == 63
    x = np.array([f['a'] for f in features])
    y = np.log(np.maximum(.1, 100 - np.array([f['score'] for f in features])))
    w = ridge(x, y, 4.)
    np.testing.assert_allclose(w, np.loadtxt('prev/weights-' + e), atol=1e-8)
    return cases, families, x, y


def measured(e, tmp):
    cases, families, x, y = fitting(e)
    dest = Path('outcomes-' + e + '.jsonl')
    done = list(records(dest)) if dest.exists() else []
    for i, row in enumerate(done):
        assert row['base'] == cases[i][0]['stream']
    with dest.open('a') as f:
        for i, (r, m) in enumerate(cases):
            if i < len(done):
                continue
            train = families != families[i]
            w = ridge(x[train], y[train], 4.)
            estimate = w[0] + x[i] @ w[1:]
            np.savetxt('weights', w)
            src = Path(m['path'])
            assert run.sha(src) == m['sha256']
            out, trace = tmp / 'out.jxl', tmp / 'trace.jsonl'
            trace.unlink(missing_ok=True)
            out.unlink(missing_ok=True)
            env = dict(os.environ, P2_DIST='1', JPXL_RATE_TRACE='1', JPXL_QUALITY_TRACE=str(trace))
            trial = run.invoke(run.cmd(src, out, r['key'], 4), 4, env)
            assert trial['rc'] == 0, trial['log'][-500:]
            summary = json.loads(trace.read_text())
            assert summary['achieved_score'] >= summary['requested_score']
            retarget = next(s for s in trial['log'].splitlines() if s.startswith('retarget '))
            _, us, beta, predicted, step, _ = retarget.split()
            assert abs(float(predicted) - (100 - np.exp(estimate))) < 1e-5
            if float(step) == 0:
                assert run.sha(out) == r['stream']
            row = dict(base=r['stream'], predicted=float(predicted), step=float(step),
                       us=int(us), trace=summary, size=out.stat().st_size)
            print(json.dumps(row, separators=(',', ':')), file=f, flush=True)
            if (i+1) % 60 == 0 or i == len(cases)-1:
                print(e, i+1, flush=True)


if __name__ == '__main__':
    configure('postpilot')
    with tempfile.TemporaryDirectory(dir='.') as d:
        for effort in ('fast', 'balanced'):
            measured(effort, Path(d))
