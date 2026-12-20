"""Replay all development traces against the isolated production change."""
import csv
import json
import tempfile
from pathlib import Path
import run
from capture import records

run.check()
meta={r['name']:r for r in run.rows()}
run.PINS['exact']=run.sha('exact')
print('exact',run.PINS['exact'],flush=True)
original=run.cmd
def cmd(*args):
    a=original(*args)
    a[0]='./exact'
    return a
run.cmd=cmd
with tempfile.TemporaryDirectory(dir='.') as folder,open('identity.csv','x') as f:
    out=csv.writer(f,lineterminator='\n')
    out.writerow(['image','effort','q','routed','pixel','sha'])
    rows=[r for effort in ['fast','balanced'] for r in records(effort+'.jsonl')]
    assert len(rows)==1164
    rows.sort(key=lambda r:(bool(r['trace'].get('routed_candidates')),r['ns']))
    for r in rows:
        m=meta[r['image']]
        assert m['split']=='development'
        a=run.run(m,r['key'],Path(folder),trace=True,known=r['stream'])
        assert a['ok'],(r['image'],r['key'],a['log'])
        t=json.loads(a['trace'])
        def path(v):
            return (v['achieved_score'],v['status'],[(p['rung'],p['score']) for p in v['probes']],
                    [(p['score'],p['bytes']) for p in v.get('routed_candidates',[])])
        assert path(t)==path(r['trace'])
        out.writerow([r['image'],t['effort'],r['key'][-2:],int(bool(t.get('routed_candidates'))),t['pixel_probes'],a['stream']])
        f.flush()
print('verified',len(rows))
