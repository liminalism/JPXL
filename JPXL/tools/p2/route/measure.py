"""Development only, using archived P1 traces and P0 launch controls."""
import csv
import json
import os
from pathlib import Path
import tempfile
import run

run.check()
assert run.sha('p1')=='812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af'
for binary in ['p1','trial']:
    run.PINS[binary]=run.sha(binary)
print(run.PINS,flush=True)
meta={r['name']:r for r in run.rows()}
old=[json.loads(line) for e in ['fast','balanced'] for line in open(e+'.jsonl')]
assert len(old)==1164 and all(meta[r['image']]['split']=='development' for r in old)
screen=set(sorted({meta[r['image']]['family'] for r in old})[::4])
original=run.cmd
def cmd(*args):
    a=original(*args)
    a[0]='./'+exe
    return a
run.cmd=cmd

def emit(file,row):
    if not file.tell():
        csv.DictWriter(file,row).writeheader()
    csv.DictWriter(file,row).writerow(row)
    file.flush()

def test(r,binary,**opts):
    global exe
    exe=binary
    info=meta[r['image']]
    health=run.health()
    assert health['available']>=8*2**30 and not health['swap']
    out=run.run(info,r['key'],tmp,**opts)
    assert out['ok'] and 'route-fallback' not in out['log'],out
    return out

with tempfile.TemporaryDirectory(dir='.') as folder:
    tmp=Path(folder)
    os.environ['P2_ROUTE']='1'
    with open('routes3.csv','x') as f:
        for r in old:
            t=r['trace']
            if not t.get('routed_candidates'):
                continue
            info=meta[r['image']]
            q=int(r['key'][-2:])
            early=q>=75 and t['content_hint']['unique_colours']<=3072
            a=test(r,'trial',trace=True) if early else r
            tr=json.loads(a['trace']) if early else t
            assert bool(tr.get('early'))==early
            score=tr['achieved_score'] if early else float(r['log'].split('achieved=')[1].split()[0])
            assert score>=q
            palette=tr['routed_candidates']
            exact=palette[-1]['exact'] and palette[-1]['bytes']==a['size'] and not palette[-1]['pruned']
            attempts=sum(not x['exact'] for x in palette)
            full=attempts+tr.get('pixel_probes',0)
            emit(f,dict(image=r['image'],family=info['family'],screen=int(info['family'] in screen),
                        effort=t['effort'],q=q,early=int(early),exact=int(exact),
                        palette=attempts,full=full,one=int(full==1 and not exact),
                        base_full=t['pixel_probes']+sum(not x['exact'] for x in t['routed_candidates']),
                        base_bytes=r['size'],size=a['size'],same=int(a['stream']==r['stream']),
                        base_score=r['metrics']['ssimulacra2'],score=a['metrics']['ssimulacra2'],
                        internal=score,base_ns=r['ns'],ns=a['ns'],sha=a['stream']))
    del os.environ['P2_ROUTE']
    print('routes done',flush=True)
    os.environ['P2_CACHE']='1'
    with open('cache3.csv','x') as f:
        for r in old:
            info=meta[r['image']]
            if info['family'] not in screen or not r['key'].endswith('85'):
                continue
            for n,side in enumerate('ABBA'):
                a=test(r,'trial' if side=='B' else 'p1',known=r['stream'],trace=True)
                t=json.loads(a['trace'])
                p=next(p for p in t['probes'] if p['kind']=='exact')
                emit(f,dict(image=r['image'],family=info['family'],effort=t['effort'],n=n,
                            arm=side,ns=a['ns'],rss=a['rss'],prices=t['exact_prices'],
                            full=t['pixel_probes']+sum(not x['exact'] for x in t.get('routed_candidates',[])),
                            plan=t['probes'][0]['plan_ms'],render=t['probes'][0]['millis'],
                            price=p['millis'],entropy=t['wall_by_phase']['entropy'],
                            emit=t['wall_by_phase']['emit'],sha=a['stream']))
    print('cache done',flush=True)
