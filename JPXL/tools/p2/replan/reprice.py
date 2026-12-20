"""Refresh only the small-image Balanced price on the original fitting families."""
import csv
import json
from pathlib import Path
import tempfile

from cases import SMALL, configure, encode, panel
from phases import read
import run

configure()
run.PINS.update({name:run.sha(name) for name in ('phase0','phase1')})
with tempfile.TemporaryDirectory(dir='.') as tmp, open('reprice.csv','x') as f:
    w = csv.writer(f,lineterminator='\n')
    w.writerow('image family q index control_ns trial_ns control_render_ms trial_render_ms'.split())
    n = 0
    for r,m,screen,area,q in panel():
        if screen or area >= SMALL:
            continue
        seq = ['phase0','phase1'] if n%2==0 else ['phase1','phase0']
        pairs = {}
        for binary in seq:
            result = encode(binary,m,r['key'],Path(tmp),trace=True,known=r['stream'])
            trace = json.loads(result['trace'])
            steps = list(read(result['log']))
            probes = [p for p in trace['probes'] if p['kind']=='pixel']
            assert len(steps) >= len(probes)
            data = {}
            for i,p in enumerate(probes):
                assert steps[i][0] == int(p['structure']=='reuse')
                if steps[i][0]:
                    data[i] = steps[i][-1],p['millis'],p['rung'],p['score']
            pairs[binary] = data
        a,b = pairs['phase0'],pairs['phase1']
        assert a.keys()==b.keys()
        for i in a:
            assert a[i][2:] == b[i][2:]
            w.writerow([r['image'],m['family'],q,i,a[i][0],b[i][0],a[i][1],b[i][1]])
        n += 1
        f.flush()
    assert n == 336
    print('small fitting requests',n,flush=True)
