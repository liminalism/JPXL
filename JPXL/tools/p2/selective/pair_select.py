"""Two untraced Q85 ABBA comparisons on the same high-memory host."""
import csv
from collections import defaultdict
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

import run
from train import split


def hashes(path):
    with open(path) as f:
        return {(r['effort'], r['image']): r['sha'] for r in csv.DictReader(f) if r['q']=='85'}


run.check()
run.PINS.update(p1='812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af',
                postpilot='79e95bc0b7580b004dcc408c21f819d4583b0ec117454ae9296ceb4531e6a968',
                selectpilot=run.sha('selectpilot'))
expected = {'selectpilot': hashes('select.csv'), 'postpilot': hashes('prev/post.csv')}
original = run.cmd


def cmd(*args):
    args = original(*args)
    args[0] = './' + binary
    return args


run.cmd = cmd
with tempfile.TemporaryDirectory(dir='.') as tmp, open('timing.csv','x') as f:
    w = csv.writer(f,lineterminator='\n')
    w.writerow('control effort image family control_a_ns test_a_ns test_b_ns control_b_ns ratio'.split())
    for control in ('p1', 'postpilot'):
        for e in ('fast','balanced'):
            shutil.copyfile('prev/weights-' + e, 'weights')
            ratios = defaultdict(list)
            a_times, b_times = [], []
            for r, m, screen in split(e):
                if not screen or not r['key'].endswith('85'):
                    continue
                times = []
                for side in 'ABBA':
                    binary = control if side == 'A' else 'selectpilot'
                    if binary == 'p1':
                        os.environ.pop('P2_DIST', None)
                        stream = r['stream']
                    else:
                        os.environ['P2_DIST'] = '1'
                        stream = expected[binary][e, r['image']]
                    health = run.health()
                    assert not health['swap'] and health['available'] >= 8*2**30
                    result = run.run(m, r['key'], Path(tmp), known=stream)
                    assert result['ok'], (r['image'], binary, result['log'])
                    times.append(result['ns'])
                a,b,c,d = times
                a_times.extend([a,d])
                b_times.extend([b,c])
                ratio = np.median([b/a, c/d])
                ratios[m['family']].append(ratio)
                w.writerow([control,e,r['image'],m['family'],*times,ratio])
                f.flush()
            v = [np.median(x) for x in ratios.values()]
            assert len(v)==22 and len(a_times)==len(b_times)==46
            samples = np.random.default_rng(42).choice(v,size=(10000,len(v)))
            ci = np.percentile(np.median(samples,axis=1),[2.5,97.5])
            print(control,e,np.median(v),ci, 'p95 ms',np.percentile(a_times,95)/1e6,
                  np.percentile(b_times,95)/1e6, flush=True)
