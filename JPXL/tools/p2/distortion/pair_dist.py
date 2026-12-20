"""Screen fixed binaries against P1. ABBA, no trace on timed paths."""
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile
from collections import defaultdict

import numpy as np
import run
from train import split

run.check()
run.PINS.update(p1='812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af',
                pilot=run.sha('pilot'),
                guarded=run.sha('guarded'))
orig=run.cmd
def cmd(*args):
    a=orig(*args)
    a[0]='./'+binary
    return a
run.cmd=cmd
with tempfile.TemporaryDirectory(dir='.') as td,open('timing.csv','x') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('mode effort image family p1a_ns test_a_ns test_b_ns p1b_ns ratio'.split())
    for mode in ['isolated','combined','strip']:
        if mode!='strip':
            refs={(r['image'],r['effort']):r['sha'] for r in csv.DictReader(open(mode+'.csv')) if r['q']=='85'}
        for e in ['fast','balanced']:
            values=defaultdict(list)
            shutil.copyfile(('pilot-fit/' if mode=='isolated' else '')+'weights-'+e,'weights')
            for r,m,screen in split(e):
                if not screen or not r['key'].endswith('85'): continue
                times=[]
                for side in 'ABBA':
                    binary='p1' if side=='A' else ('pilot' if mode=='isolated' else 'guarded')
                    for k in ['P2_DIST','P2_RISK','P2_CACHE','P2_ROUTE','P2_DRIFT']:
                        os.environ.pop(k,None)
                    expected=r['stream']
                    if side=='B' and mode!='strip':
                        os.environ.update(P2_DIST='1',P2_RISK='0.55')
                        if mode=='combined':
                            os.environ.update(P2_DRIFT='1',P2_CACHE='1',P2_ROUTE='1')
                        expected=refs[r['image'],e]
                    h=run.health()
                    assert not h['swap'] and h['available']>=8*2**30
                    a=run.run(m,r['key'],Path(td),known=expected)
                    assert a['ok'],(r['image'],mode,e,a['log'])
                    times.append(a['ns'])
                a,b,c,d=times
                ratio=np.median([b/a,c/d])
                values[m['family']].append(ratio)
                w.writerow([mode,e,r['image'],m['family'],*times,ratio])
                f.flush()
            v=[np.median(x) for x in values.values()]
            assert len(v)==22
            samples=np.random.default_rng(42).choice(v,size=(10000,len(v)))
            print(mode,e,np.median(v),np.percentile(np.median(samples,axis=1),[2.5,97.5]),flush=True)
