"""Separate fitting-only high-Q check. Never execute tile corrections here."""
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from statistics import median
import tempfile

import numpy as np
from scipy.optimize import linprog

from spatial import configure, joined, key, metrics, records, run, write
from analyze_tiles import bd, data, pct


def gap_rows(matrix,items):
    for g,(item,_) in zip(matrix,items,strict=True):
        a=g['production']
        if a['q']<=87:
            continue
        features=item[0]['trace']['source_features']
        flat=float(features['flat_fraction'])
        w,h=a['width'],a['height']
        assert (w,h)==(features['width'],features['height'])
        row=dict(image=a['image'],effort=a['effort'],family=a['family'],q=a['q'],
                 short=int(min(w,h)<=112),flat=flat,x=flat*math.sqrt(w*h/1e6),
                 internal=a['internal'],self_score=a['self_score'],djxl=a['djxl_internal'],
                 independent=a['independent'],gap=a['internal']-a['independent'])
        row.update(recon=a['internal']-a['djxl_internal'],
                   scorer=a['djxl_internal']-a['independent'],
                   own_gap=a['internal']-a['self_score'] if a['q']==95 else '',
                   decoder_gap=a['self_score']-a['djxl_internal'] if a['q']==95 else '')
        yield row


def fit(training):
    # Nonnegative 75th-quantile regression, no free intercept above the ramp.
    n=len(training)
    x=np.array([[(v['q']-87), (v['q']-87)*v['x']] for v in training])
    y=np.array([v['gap'] for v in training])
    result=linprog([0,0]+[.75]*n+[.25]*n, A_eq=np.c_[x,np.eye(n),-np.eye(n)],
                   b_eq=y, bounds=(0,None),method='highs')
    assert result.success
    return tuple(float(c) for c in result.x[:2])


def folds(gaps):
    for r in gaps:
        training=[v for v in gaps if v['effort']==r['effort'] and v['family']!=r['family']
                  and not v['short']]
        assert len(training)==122+2*r['short']
        a,b=fit(training)
        tail=pct([v['gap'] for v in training if v['q']==r['q']],90)
        cap=0 if r['short'] else max(0,min(1.25,tail))
        estimate=min(cap,(r['q']-87)*(a+b*r['x']))
        yield dict(**r,c0=a,c1=b,cap=cap,estimate=estimate)


def attempt(item,r,tmp):
    src,m,e,q=item
    source=Path(m['path'])
    assert run.sha(source)==m['sha256'] and q in (90,95)
    output=tmp/'guard.jxl'
    trace=tmp/'guard.jsonl'
    output.unlink(missing_ok=True)
    trace.unlink(missing_ok=True)
    args=run.cmd(source,output,src['key'],4)
    args[0]='./guard'
    env=dict(os.environ,P2_HIGHQ=','.join(str(r[k]) for k in ('c0','c1','cap')),
             JPXL_RATE_TRACE='1',JPXL_QUALITY_TRACE=str(trace))
    status=run.health()
    assert not status['swap'] and status['available']>=8*2**30
    out=run.invoke(args,4,env)
    assert out['rc']==0,(e,src['image'],q,out['log'][-360:])
    t=json.loads(trace.read_text())
    assert t['requested_score']==q and t['source_features']['flat_fraction']==r['flat']
    assert abs(t['score_guard']-r['estimate'])<1e-6
    out['path']=output
    return dict(effort=e,image=r['image'],family=r['family'],q=q,short=r['short'],
                guard=t['score_guard'],internal=t['achieved_score'],probes=t['pixel_probes'],
                status=t['status'],sha=run.sha(output),size=output.stat().st_size,
                **metrics(out,m,q))


def trials(items,parameters):
    root=Path('high13')
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir='.') as d:
        for i,(item,_) in enumerate(items):
            src,_,e,q=item
            if q<=87:
                continue
            path=root/f'{i:03d}.csv'
            row=parameters[src['image'],e,q]
            if not path.exists():
                write(path,[attempt(item,row,Path(d))])
                print(i,src['image'],e,q,flush=True)
            (raw,)=records(path)
            assert key(raw)==key(row)
            yield raw


def pairs(matrix):
    outcomes={key(v):v for v in records('guard_sweep.csv')}
    assert len(outcomes)==252
    for g in matrix:
        a=g['production']
        if a['q']<=87:
            yield a,dict(a,guard=0.)
            continue
        v=outcomes[key(a)]
        assert v['family']==a['family']
        for col in ('size','q','probes','short'):
            v[col]=int(v[col])
        for col in ('guard','internal','independent','djxl_internal'):
            v[col]=float(v[col])
        if not v['guard']:
            assert v['sha']==a['sha']
        if v['sha']==a['sha']:
            assert all(a[k]==v[k] for k in ('self_decode','djxl','independent','djxl_internal'))
        yield a,v


def guard_summary(ab):
    for e in ('fast','balanced'):
        all_pairs=[(a,b) for a,b in ab if a['effort']==e]
        for target in ('all',90,95):
            s=[(a,b) for a,b in all_pairs if target in ('all',a['q'])]
            yield dict(effort=e,panel=target,n=len(s),guard=median(b['guard'] for a,b in s),
                internal=sum(b['internal']<a['q'] for a,b in s),
                guard_shortfall=sum(b['internal']<a['q']+b['guard'] for a,b in s),
                same=sum(a['sha']==b['sha'] for a,b in s),
                base_misses=sum(a['independent']<a['q'] for a,b in s),
                misses=sum(b['independent']<a['q'] for a,b in s),
                new_misses=sum(b['independent']<a['q']<=a['independent'] for a,b in s),
                base_worst=max(0,max(a['q']-a['independent'] for a,b in s)),
                worst=max(0,max(a['q']-b['independent'] for a,b in s)),
                size_ratio=median(b['size']/a['size'] for a,b in s),
                size_delta=sum(b['size']-a['size'] for a,b in s),
                worse=sum(b['independent']<a['independent'] for a,b in s))


def guard_curves(ab):
    sets=defaultdict(list)
    for a,b in ab:
        sets[a['effort'],a['family']].append((a,b))
    for (e,f),s in sorted(sets.items()):
        assert len(s)==6
        value,span=bd([(b['size'],b['independent']) for a,b in s],
                      [(a['size'],a['independent']) for a,b in s])
        yield dict(effort=e,family=f,bd_pct=value if value is not None else '',
                   skipped=span if value is None else '')


if __name__=='__main__':
    configure()
    items=joined()
    matrix=data()
    parameters=list(folds(list(gap_rows(matrix,items))))
    write(Path('gaps.csv'),parameters)
    run.PINS['guard']=Path('guard.sha').read_text().split()[0]
    run.check()
    results=list(trials(items,{key(r):r for r in parameters}))
    write(Path('guard_sweep.csv'),results)
    ab=list(pairs(matrix))
    write(Path('guard_summary.csv'),list(guard_summary(ab)))
    write(Path('guard_bd.csv'),list(guard_curves(ab)))
