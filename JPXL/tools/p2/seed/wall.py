"""Untraced ABBA on the final renderer-only binary."""
import csv
from pathlib import Path
import tempfile
import numpy as np
import run
from capture import records

run.check()
run.PINS.update(p1='812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af',
                exact='7949fa2a167cd00e5887026a4cc99f7335c4fa6cfc7ec4a075b2525a8447472e')
original=run.cmd
def cmd(*args):
    a=original(*args)
    a[0]='./'+exe
    return a
run.cmd=cmd
meta={r['name']:r for r in run.rows()}
with tempfile.TemporaryDirectory(dir='.') as td,open('wall.csv','x') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['effort','image','family','p1a_ns','exact_a_ns','exact_b_ns','p1b_ns','ratio'])
    for effort in ('fast','balanced'):
        refs=list(records(effort+'.jsonl'))
        screen=sorted({meta[r['image']]['family'] for r in refs})[::4]
        values={}
        for r in refs:
            info=meta[r['image']]
            assert info['split']=='development'
            if info['family'] not in screen or r['trace'].get('routed_candidates') or not r['key'].endswith('-85'):
                continue
            times=[]
            for exe in ['p1','exact','exact','p1']:
                h=run.health()
                assert h['available']>=8*2**30 and not h['swap']
                m=run.run(info,r['key'],Path(td),known=r['stream'])
                assert m['ok']
                times.append(m['ns'])
            a,b,c,d=times
            ratio=np.median([b/a,c/d])
            values.setdefault(info['family'],[]).append(ratio)
            w.writerow([effort,r['image'],info['family'],*times,ratio])
            f.flush()
        ratios=[np.median(x) for x in values.values()]
        assert len(ratios)==22
        samples=np.random.default_rng(42).choice(ratios,size=(10000,len(ratios)))
        print(effort,np.median(ratios),np.percentile(np.median(samples,axis=1),[2.5,97.5]),flush=True)
