"""Estimate the log-scale cushion from P1 training families only."""
import json
import math
import numpy as np
from pathlib import Path
from scipy.optimize import minimize

import run
from capture import records


def sample(r):
    t = r['trace']
    p = t['probes'][0]
    q = t['requested_score']
    a = t['transform_features']
    s = t['source_features']
    x = math.log(15/(100-q))
    # Features must exist before any render. Never use a filename, family,
    # chosen size or a classifier label to steer the live controller.
    features = [1,x,math.log(s['width']*s['height']/100000.0),
                a['ln_ac_y_mean']+4,math.log(.001+a['chroma_ac_ratio']),
                math.log(.01+a['high_low_ratio']), a['near_zero_frac_1e3'],
                s['flat_fraction'],a['directional_asymmetry'],
                a['ln_ac_y_q90']-a['ln_ac_y_q50']]
    # Use a bracket when present. Otherwise estimate the crossing locally
    # using the predictor's slope; cap extrapolation on flat/OOD curves.
    points = [(math.log(v['effective_scale']/p['effective_scale']),
               math.log(max(.1,100-v['score'])/(100-q))) for v in t['probes'] if v['kind']=='pixel']
    above = sorted((x,y) for x,y in points if y<=0)
    below = sorted((x,y) for x,y in points if y>0)
    if above and below and above[0][0]>below[-1][0]:
        x0,y0 = below[-1]
        x1,y1 = above[0]
        crossing = x0+(x1-x0)*y0/(y0-y1)
    else:
        best = min(points,key=lambda z:abs(z[1]))
        crossing = best[0]+best[1]/.85
    return features, np.clip(crossing,-.5,.8)


def fit(e):
    meta={r['name']:r for r in run.rows()}
    data=list(records(e+'.jsonl'))
    assert len(data)==582 and all(meta[r['image']]['split']=='development' for r in data)
    families=sorted(set(meta[r['image']]['family'] for r in data))
    excluded=set(families[::4])
    training=[r for r in data if meta[r['image']]['family'] not in excluded and
              not r['trace'].get('routed_candidates') and
              not r['trace']['prediction']['fallback_reason']]
    X,y=map(np.array,zip(*(sample(r) for r in training)))
    def loss(w):
        err=y-X@w
        return np.mean(np.sqrt(err**2+.0009))+.2*np.sum(w[1:]**2)
    model=minimize(loss,np.zeros(X.shape[1]),method='BFGS',tol=1e-8).x
    residual=y-X@model
    print(e,len(training),'residual',np.round(np.percentile(residual,[10,50,85,90,95,97,99]),3),
          'raw',np.round(np.percentile(y,[10,50,85,90,95,97,99]),3))
    print(e,'weights',np.round(model,5))
    return dict(weights=model.tolist(),padding=np.percentile(residual,95),families=len(families)-len(excluded))


if __name__=='__main__':
    run.check()
    Path('model.json').write_text(json.dumps({e:fit(e) for e in ('fast','balanced')}))
