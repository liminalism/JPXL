"""Check both changes together against the archived P1 streams."""
import csv
import json
import os
from pathlib import Path
import tempfile

import run

run.check()
run.PINS['guarded']=run.sha('guarded')
print('guarded',run.PINS['guarded'],flush=True)
os.environ.update(P2_CACHE='1',P2_ROUTE='1')
original=run.cmd
def cmd(*args):
    a=original(*args)
    a[0]='./guarded'
    return a
run.cmd=cmd
meta={r['name']:r for r in run.rows()}
old={(r['image'],r['key']):r for e in ['fast','balanced'] for r in map(json.loads,open(e+'.jsonl'))}
with open('routes3.csv') as f:
    routes=list(csv.DictReader(f))
assert len(routes)==132
with tempfile.TemporaryDirectory(dir='.') as tmp, open('guarded.csv','x') as f:
    writer=csv.writer(f)
    writer.writerow(['effort','image','screen','q','early','palette','full','exact','one','ns','sha'])
    for r in sorted(routes,key=lambda r:int(r['same'])):
        if r['early']!='1':
            continue
        e,i,q=r['effort'],r['image'],int(r['q'])
        assert meta[i]['split']=='development'
        k=f'q-{e}-{q}'
        baseline=old[i,k]
        a=run.run(meta[i],k,Path(tmp),trace=True,known=baseline['stream'])
        assert a['ok'],(i,k,a['log'])
        t=json.loads(a['trace'])
        palette=t['routed_candidates']
        assert len(palette)==len(baseline['trace']['routed_candidates'])
        count=sum(not x['exact'] for x in palette)
        full=t.get('pixel_probes',0)+count
        winner=baseline['trace']['routed_candidates'][-1]
        exact=winner['exact'] and winner['bytes']==a['size'] and not winner['pruned']
        writer.writerow([e,i,r['screen'],q,int(t.get('early',False)),count,full,int(exact),
                         int(full==1 and not exact),a['ns'],a['stream']])
        f.flush()
for e in ('fast','balanced'):
    rows=[r for r in csv.DictReader(open('guarded.csv')) if r['effort']==e]
    assert len(rows)==36
    print(e,{k:sum(int(r[k]) for r in rows) for k in ('early','palette','full','exact','one')})
