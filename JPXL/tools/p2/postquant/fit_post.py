"""Use P1's first canonical score on each fitting request."""
from pathlib import Path
import numpy as np
import run
from capture import records
from train import collect, ridge

run.check()
run.PINS['pilot'] = run.sha('pilot')
for effort in ('fast', 'balanced'):
    if not Path('fit-'+effort+'.jsonl').exists():
        collect(effort)
    rows = list(records('fit-'+effort+'.jsonl'))
    families = np.array([r['family'] for r in rows])
    X = np.array([r['a'] for r in rows])
    assert X.shape == (378,35) and len(set(families)) == 63
    y = np.log(np.maximum(.1,100-np.array([r['score'] for r in rows])))
    # Fit log loss using the first plan. Compare to a seed-only model
    # on exactly the same leave-family-out folds.
    for features in (X[:,30:], X):
        pred = np.empty_like(y)
        for family in set(families):
            test = families == family
            w = ridge(features[~test], y[~test], 4.)
            pred[test] = w[0] + features[test] @ w[1:]
        print(effort,features.shape[1],np.percentile(abs(y-pred),[50,90]),
              np.percentile(abs(np.exp(y)-np.exp(pred)),[50,90]),flush=True)
    np.savetxt('weights-'+effort,ridge(X,y,4.))
