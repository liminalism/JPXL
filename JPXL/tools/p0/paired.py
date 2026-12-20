"""Interleaved P0 timings. Run on a dedicated runtime after its grid process exits."""
import json
import argparse
import statistics
import tempfile
from pathlib import Path

import numpy as np
from run import D, PANEL, check, health, host, rows, run

def median_ci(ratios):
    # Each block contains both orders. Preserve the within-block covariance.
    pairs=np.array(ratios).reshape(-1,2)
    draws=np.random.default_rng(42).integers(0,len(pairs),(2000,len(pairs)))
    lo,hi=np.percentile(np.median(pairs[draws],axis=(1,2)),[2.5,97.5])
    return float(lo),statistics.median(ratios),float(hi)

def calibrate(row,key,tmp,log,extend):
    def trial(k,t=4):
        r=run(row,k,tmp,t)
        log(r,phase='calibrate')
        if not r['ok']:
            raise ValueError('calibration failed '+k)
        return r
    primary=trial(key)
    if key.startswith('m-'):
        return primary,trial('c-7-0'),True
    score=lambda r:r['metrics']['ssimulacra2']
    target=score(primary)
    tests={}
    def probe(d):
        if d not in tests:
            tests[d]=trial(f'c-7-{d}')
    for d in ((.01,.125,.25,.375)+D if extend else D):
        probe(d)
    def closest():
        return min(tests,key=lambda d:(abs(score(tests[d])-target),tests[d]['size'],d))
    for _ in range(8):
        if abs(score(tests[closest()])-target)<=.5:
            break
        ds=sorted(tests)
        brackets=[(a,b) for a,b in zip(ds,ds[1:])
                  if (score(tests[a])-target)*(score(tests[b])-target)<0]
        if not brackets:
            break
        a,b=min(brackets,key=lambda p:(p[1]-p[0],p[0]))
        probe((a+b)/2)
    ref=tests[closest()]
    return primary,ref,abs(score(ref)-target)<=.5

def bench(row,key,tmp,log,extend=False):
    a,b,match=calibrate(row,key,tmp,log,extend)
    # Independent warmed single-thread control pair. Check any distinct streams.
    for r in [a,b]:
        ctrl=run(row,r['key'],tmp,1)
        log(ctrl,phase='control',match=match,identity=ctrl.get('stream')==r['stream'])
        if not ctrl['ok']:
            raise ValueError('control failed')
    ratios=[]
    for block in range(24):
        order=[a,b,b,a] if block%2==0 else [b,a,a,b]
        for pos in [0,2]:
            timings={}
            for index in [pos,pos+1]:
                base=order[index]
                h=health()
                r=run(row,base['key'],tmp,4,known=base['stream'])
                log(r,phase='timed',match=match,block=block,index=index,health=h)
                if not r['ok'] or h['available']<8*2**30 or h['swap']:
                    raise ValueError('unstable hash, execution failure or memory pressure')
                timings[base['key']]=r['ns']
            ratios.append(timings[a['key']]/timings[b['key']])
        if len(ratios) in (12,24,48):
            lo,mid,hi=median_ci(ratios)
            if (hi-lo)/2<=.05*mid:
                break
    return dict(match=match,ref=b['key'],pairs=len(ratios),ci=[lo,mid,hi],
                precise=bool((hi-lo)/2<=.05*mid))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--extend',action='store_true',help='Separate lower-distance calibration on unmatched anchors')
    extend=p.parse_args().extend
    check()
    by_name={r['name']:r for r in rows()}
    file=Path('extended.jsonl' if extend else 'times.jsonl')
    if extend:
        selected={r['image'] for r in map(json.loads,Path('times.jsonl').read_text().splitlines())
                  if r['phase']=='summary' and r.get('match') is False}
    else:
        selected=set(PANEL)
    done=set()
    if file.exists():
        for s in file.read_text().splitlines():
            row=json.loads(s)
            if row['phase']=='summary' and 'error' not in row:
                done.add(row['image'])
    with tempfile.TemporaryDirectory(dir='.') as tmp,file.open('a') as f:
        def log(r,**extra):
            print(json.dumps({**r,**extra},separators=(',',':')),file=f,flush=True)
        log(host(),phase='host')
        for name,key in PANEL.items():
            if name in done or name not in selected:
                continue
            try:
                result=bench(by_name[name],key,Path(tmp),log,extend)
            except (ValueError,OSError) as e:
                result={'error':str(e)}
            log(result,image=name,key=key,phase='summary')
            print(name,key,result,flush=True)

if __name__=='__main__':
    main()
