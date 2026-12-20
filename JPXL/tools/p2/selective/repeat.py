"""Check within-host stability on a fixed small control subset."""
import csv
import tempfile
from pathlib import Path

import run
from capture import configure

configure('p1')
meta = {m['name']:m for m in run.rows() if m['split']=='development'}
with open('reference.csv') as f:
    rows = [r for r in csv.DictReader(f) if r['screen']=='1' and r['effort']=='fast']
with tempfile.TemporaryDirectory(dir='.') as tmp, open('repeat.csv','x') as f:
    out = csv.writer(f,lineterminator='\n')
    out.writerow(['image','q','same_stream','same_djxl_output','prior','fresh','repeat'])
    for q in run.Q:
        # Two smallest frames per target, independent of measured scores.
        candidates = [r for r in rows if int(r['q'])==q]
        assert len(candidates)==23
        def key(r):
            m = meta[r['image']]
            return m['width']*m['height'], r['image']
        for r in sorted(candidates,key=key)[:2]:
            m = meta[r['image']]
            v = run.run(m,'q-fast-'+str(q),Path(tmp))
            assert v['ok'] and v['stream']==r['sha']
            out.writerow([r['image'],q,1,int(v['oracle']==r['djxl_hash']),r['prior'],r['fresh'],
                          v['metrics']['ssimulacra2']])
