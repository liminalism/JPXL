"""Non-routed P2 development screen. Keep scoring out of paired timing."""
from pathlib import Path
import csv
import json
import os
import sys
import tempfile

import run
from capture import records
from analyze import unpack

run.check()
assert run.sha('p1')=='812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af'
for name in ['p1','seed']:
    run.PINS[name]=run.sha(name)
meta={r['name']:r for r in run.rows()}
original=run.cmd
def cmd(*args):
    a=original(*args)
    a[0]='./'+binary
    return a
run.cmd=cmd

mode=sys.argv[1]
if mode!='guide':
    os.environ['P2_OFFSET']=mode
else:
    assert 'P2_OFFSET' not in os.environ
with tempfile.TemporaryDirectory(dir='.') as root,open('trial-'+mode+'.csv','x') as f:
    for effort in ('fast','balanced'):
        data=list(records(effort+'.jsonl'))
        assert len(data)==582 and all(meta[r['image']]['split']=='development' for r in data)
        families=sorted({meta[r['image']]['family'] for r in data})
        for r in data:
            info=meta[r['image']]
            if info['family'] not in families[::4] or r['trace'].get('routed_candidates'):
                continue
            q=int(r['key'][-2:])
            if mode=='guide' and q!=85:
                continue
            old=unpack(r,info)
            for n,arm in enumerate('ABBABAAB' if mode=='guide' else 'B'):
                h=run.health()
                assert h['available']>=8*2**30 and not h['swap']
                binary='seed' if arm=='B' else 'p1'
                a=run.run(info,r['key'],Path(root),trace=True,known=r['stream'] if mode=='guide' else None)
                assert a['ok'],(r['image'],r['key'],a['log'])
                t=a['trace']=json.loads(a['trace'])
                if mode=='guide':
                    a['metrics']=r['metrics']
                    assert [(p['rung'],p['score']) for p in t['probes']]==[(p['rung'],p['score']) for p in r['trace']['probes']]
                m=unpack(a,info)
                assert m['internal']>=q and not m['routed']
                first=t['probes'][0]
                row=dict(effort=effort,image=r['image'],family=info['family'],q=q,n=n,arm=arm,
                         ns=a['ns'],rss=a['rss'],first_render=first['render_ms'],
                         first_score=first['metric_ms'],first_plan=first['plan_ms'],
                         base_size=old['size'],size=a['size'],base_score=old['independent'],
                         score=m['independent'],internal=m['internal'],full=m['full'],
                         one=m['one'],base_one=old['one'],prices=m['prices'],rescue=m['rescue'],
                         shortcut=m['shortcut'],sha=a['stream'])
                if not f.tell():
                    writer=csv.DictWriter(f,list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
        print(mode,effort,'done',flush=True)
