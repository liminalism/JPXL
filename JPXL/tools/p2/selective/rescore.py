"""Refresh the frozen reference scores on the same host as new corrections."""
from pathlib import Path
import csv
import tempfile

from capture import configure, records
from train import split
import run

configure('p1')
with tempfile.TemporaryDirectory(dir='.') as tmp, open('reference.csv','x') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow('effort image q screen prior fresh delta sha djxl_hash'.split())
    for e in ['fast','balanced']:
        selected = {(r['image'],r['key']) for r,m,test in split(e) if test}
        meta = {m['name']:m for m in run.rows() if m['split']=='development'}
        targets = []
        for r in records(e+'.jsonl'):
            screen = (r['image'],r['key']) in selected
            if screen or (r['image'] in run.B8 and r['key'].endswith('-95')):
                targets.append((r, screen))
        # Start with smaller assets. Preserve all cases, including the routed controls.
        def area(pair):
            m = meta[pair[0]['image']]
            return m['width'] * m['height']
        for i,(r,screen) in enumerate(sorted(targets,key=area),1):
            m = meta[r['image']]
            result = run.run(m, r['key'], Path(tmp))
            assert result['ok'] and result['stream']==r['stream'], (r['key'],r['image'])
            x = r['metrics']['ssimulacra2']
            y = result['metrics']['ssimulacra2']
            writer.writerow([e,r['image'],r['key'][-2:],int(screen),x,y,y-x,r['stream'],result['oracle']])
            f.flush()
            if i%50==0 or i==len(targets):
                print(e,i,len(targets),flush=True)
