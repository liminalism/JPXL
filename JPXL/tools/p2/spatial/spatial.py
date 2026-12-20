"""Colab fitting-only native tile sweep, with fresh local controls."""
import json
import math
import os
from pathlib import Path
import tempfile

import run
from finalist import panel, records, write

ARMS = ('production','tile_1pt','tile_2pt')
ALL = ('production','zero',*ARMS[1:])
FIELDS = ('m k s0 s1 step actual beta safe limited selected total select_us '
          'level_us quant_us second_us collect_us').split()


def configure():
    assert not any(k.startswith(('P2_', 'JPXL_')) for k in os.environ)
    run.PINS.update(json.loads(Path('pins13.json').read_text()))
    run.check()
    info = run.host()
    path = Path('spatial.host')
    if not path.exists():
        path.write_text(json.dumps(info))
    expected = json.loads(path.read_text())
    for k in ('host','topology','binaries','cpu','ram'):
        assert info[k]==expected[k]
    assert expected['ram']>47*2**30


def key(r):
    return r['image'],r['effort'],int(r['q'])


def joined():
    cases = {key(r):r for r in records('prior/cases.csv')}
    old = {(key(r),r['arm']):r for r in records('prior/replay.csv')}
    assert len(cases)==756 and len(old)==3024
    rows = []
    for item in panel():
        src,m,e,q=item
        idx=src['image'],e,q
        c=cases[idx]
        a,z=old[idx,'production'],old[idx,'zero']
        assert c['family']==m['family'] and int(c['selected'])==int(z['winner'])
        assert a['sha']==src['stream'] and z['scale']==a['scale']
        rows.append((item,dict(prod=a['sha'],fixed=z['sha'],original=int(a['scale']),
                         winner=int(z['final_scale']),oracle=int(c['exact_probes']),
                         ceiling=int(c['exact_eligible']),bucket=c['bucket'])))
    return rows


def encode(item,arm,tmp,trace=False,check=False):
    src,m,e,q=item
    assert arm in ALL
    ref=Path(m['path'])
    assert run.sha(ref)==m['sha256']
    stream,log=tmp/'candidate.jxl',tmp/'quality.jsonl'
    stream.unlink(missing_ok=True)
    log.unlink(missing_ok=True)
    args=run.cmd(ref,stream,src['key'],4)
    args[0]='./optimized' if arm=='production' else './spatial'
    env=dict(os.environ)
    if arm=='zero':
        env['P2_FIXED']='1'
    if arm in ARMS[1:]:
        env['P2_TILE']=arm
    if check:
        env['P2_CHECK']='1'
    if trace:
        env.update(JPXL_RATE_TRACE='1', JPXL_QUALITY_TRACE=str(log))
    health=run.health()
    assert not health['swap'] and health['available']>=8*2**30
    out=run.invoke(args,4,env)
    assert out['rc']==0,(src['image'],e,q,arm,out['log'][-700:])
    out.update(sha=run.sha(stream),size=stream.stat().st_size,path=stream)
    if trace:
        out['trace']=json.loads(log.read_text())
    return out


def metrics(out,m,q):
    ref=Path(m['path'])
    dest=out['path'].with_suffix(ref.suffix)
    own=run.decode(out['path'],dest,True)
    self_score=run.score(ref,dest)['ssimulacra2_jpxl'] if q==95 else ''
    djxl=run.decode(out['path'],dest,False)
    s=run.score(ref,dest)
    return dict(self_decode=own,self_score=self_score,djxl=djxl,
                independent=s['ssimulacra2'],djxl_internal=s['ssimulacra2_jpxl'])


def readout(item,prior,arm,out):
    src,m,e,q=item
    t=out['trace']
    probes=[p for p in t['probes'] if p['kind']=='pixel']
    assert t['pixel_probes']==len(probes)>0 and not t['surrogate_probes']
    assert not t.get('routed_candidates') and not t['policy_trials']
    assert t['requested_score']==q and t['score_guard']==0
    assert t['predicted_rung']==src['trace']['predicted_rung']
    assert t['final_exact_bytes']==out['size']
    p=probes[0]
    tile=dict.fromkeys(FIELDS,'')
    if arm in ARMS[1:]:
        (values,)=[s.split()[1:] for s in out['log'].splitlines() if s.startswith('tile13 ')]
        tile={k:(float(v) if k in ('s0','s1','beta') else int(v))
              for k,v in zip(FIELDS,values,strict=True)}
        assert tile['actual']==p['effective_scale']
        n=tile['m']
        expected=0 if n<=3 else 2 if n<=16 or m['width']*m['height']<65536 else 4 if n<=128 else 8
        assert tile['k']==expected
        if tile['safe'] or not tile['k']:
            assert p['effective_scale']==prior['original'] and tile['selected']==0
        elif arm=='tile_2pt' and not tile['limited']:
            assert 0<tile['selected']<=tile['total']
            assert .25<=abs(math.log2(tile['step']/prior['original']))<=1.25
        assert p['structure']==('fresh' if tile['actual']==prior['original'] else 'reuse')
    else:
        assert out['sha']==prior['prod' if arm=='production' else 'fixed']
        assert p['effective_scale']==prior['original']
    return dict(image=src['image'],family=m['family'],effort=e,q=q,
                width=m['width'],height=m['height'],arm=arm,
                original=prior['original'],winner=prior['winner'],oracle=prior['oracle'],
                ceiling=prior['ceiling'],bucket=prior['bucket'],**tile,
                start=p['effective_scale'],first_score=p['score'],
                probes=len(probes),plans=t['work']['pixel_plans'],prices=t['exact_prices'],
                builds=t['structural_builds'],status=t['status'],internal=t['achieved_score'],
                size=out['size'],sha=out['sha'])


def request(item,prior,tmp):
    cache,g={},{}
    for arm in ALL:
        out=encode(item,arm,tmp,trace=True)
        row=readout(item,prior,arm,out)
        if row['sha'] not in cache:
            cache[row['sha']]=metrics(out,item[1],item[3])
        g[arm]=dict(**row,**cache[row['sha']])
    a,z,b,c=g.values()
    assert a['first_score']==z['first_score'] and z['builds']==1
    for k in ('s0','m','k','safe'):
        assert b[k]==c[k]
    for v in (b,c):
        if v['start']==v['original']:
            assert v['sha']==a['sha'] and v['probes']==a['probes']
    return list(g.values())


def sweep():
    root=Path('sweep13')
    root.mkdir(exist_ok=True)
    rows=[]
    with tempfile.TemporaryDirectory(dir='.') as d:
        for i,(item,prior) in enumerate(joined()):
            src,m,e,q=item
            path=root/f'{i:03d}.csv'
            if not path.exists():
                write(path,request(item,prior,Path(d)))
                print(i+1,src['image'],e,q,flush=True)
            block=records(path)
            assert [r['arm'] for r in block]==list(ALL)
            assert all(key(r)==(src['image'],e,q) for r in block)
            assert block[0]['sha']==prior['prod'] and block[1]['sha']==prior['fixed']
            assert run.sha(Path(m['path']))==m['sha256']
            rows.extend(block)
    assert len(rows)==3024
    write(Path('sweep.csv'),rows)


if __name__=='__main__':
    configure()
    sweep()
