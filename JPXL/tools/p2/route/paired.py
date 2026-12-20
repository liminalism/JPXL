"""Trace-free paired cache + route screen on affected Q85 cases."""
import csv
import json
import os
import tempfile
from pathlib import Path
import run
import numpy as np

run.check()
run.PINS.update(p1='812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af',
                trial='3af4b626bdd7e7d876a5c0054c2771860bd9a729e52e1e4a01da5f04247d4cb8')
meta={r['name']:r for r in run.rows()}
base={(r['image'],r['key']):r['stream'] for e in ['fast','balanced']
      for r in map(json.loads,open(e+'.jsonl'))}
original=run.cmd
def cmd(*args):
    a=original(*args)
    a[0]='./'+binary
    return a
run.cmd=cmd
os.environ.update(P2_CACHE='1',P2_ROUTE='1')
with open('routes3.csv') as f:
    routes=list(csv.DictReader(f))
assert len(routes)==132
with tempfile.TemporaryDirectory(dir='.') as tmp, open('paired3.csv','x') as f:
    writer=csv.writer(f)
    writer.writerow(['effort','image','screen','p1a_ns','trial_a_ns','trial_b_ns','p1b_ns','ratio'])
    for r in routes:
        if r['early']!='1' or r['q']!='85':
            continue
        image=r['image']
        assert meta[image]['split']=='development'
        k='q-'+r['effort']+'-85'
        times=[]
        for binary in ['p1','trial','trial','p1']:
            h=run.health()
            assert not h['swap'] and h['available']>=8*2**30
            expected=r['sha'] if binary=='trial' else base[image,k]
            x=run.run(meta[image],k,Path(tmp),4,known=expected)
            assert x['ok'],x
            times.append(x['ns'])
        a,b,c,d=times
        writer.writerow([r['effort'],image,r['screen'],*times,np.median([b/a,c/d])])
        f.flush()
for e in ['fast','balanced']:
    v=[float(r['ratio']) for r in csv.DictReader(open('paired3.csv')) if r['effort']==e]
    print(e,len(v),np.median(v),max(v))
