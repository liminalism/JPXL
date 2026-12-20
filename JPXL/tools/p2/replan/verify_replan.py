"""Same-host pixel, verification and stream controls, separate from timing."""
import csv
import json
import os
from pathlib import Path
import tempfile

from analyze import unpack
from capture import records
import run
from cases import configure, encode, panel


def navigation(row):
    t = row['trace']
    return (
        t['status'], t['achieved_score'], t['final_exact_bytes'],
        t['pixel_probes'], t['exact_prices'], t['structural_builds'],
        [(p['kind'],p['structure'],p['rung'],p['score'],p['bytes']) for p in t['probes']],
    )


def check(r,m,screen,tmp):
    # Independent scorer operates on the one shared stream after both
    # encoders have produced it. All inputs and binaries are hash-pinned.
    base = encode('cursor',m,r['key'],tmp,trace=True,known=r['stream'])
    candidate = encode('optimized',m,r['key'],tmp,trace=True)
    assert candidate['stream'] == base['stream'] and candidate['size']==base['size']
    for out in (base,candidate):
        out['trace'] = json.loads(out['trace'])
    assert navigation(base) == navigation(candidate), (r['key'],m['name'])
    a = unpack(base,m)
    b = unpack(candidate,m)
    assert a['internal']==b['internal'] and b['internal']>=b['q']
    return dict(effort=b['effort'],image=m['name'],family=m['family'],q=b['q'],
                screen=int(screen),december=int(m['name'] in run.B8 and b['q']==95),
                area=m['width']*m['height'],full=b['full'],one=b['one'],routed=b['routed'],
                prices=b['prices'],rescue=b['rescue'],internal=b['internal'],
                independent=b['independent'],size=b['size'],sha=b['hash'],
                self_decode=candidate['self'],djxl_decode=candidate['oracle'])


def cases():
    seen = set()
    for r,m,screen,area,q in panel():
        if screen:
            seen.add((r['image'], r['key']))
            yield r,m,True
    meta = {m['name']:m for m in run.rows() if m['split']=='development'}
    for e in ('balanced','fast'):
        for r in records(e+'.jsonl'):
            if (r['image'] in run.B8 and r['key'].endswith('-95')
                    and (r['image'],r['key']) not in seen):
                yield r,meta[r['image']],False


def extra(tmp):
    # Smoke the shared rate-search workspace and alternative dispatch.
    meta = {m['name']:m for m in run.rows() if m['split']=='development'}
    with open('extra.csv','x') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['image','key','threads','disable_avx2','size','sha'])
        for image in ('art_20_f24b3720','edge_bike_1024'):
            for key in ('q-balanced-85','q-fast-85','b-balanced-1.5'):
                for threads,disable in [(4,False),(1,False),(4,True)]:
                    if disable:
                        os.environ['JPXL_DISABLE_AVX2']='1'
                    else:
                        os.environ.pop('JPXL_DISABLE_AVX2',None)
                    a = encode('cursor',meta[image],key,tmp,t=threads)
                    b = encode('optimized',meta[image],key,tmp,t=threads,known=a['stream'])
                    writer.writerow([image,key,threads,int(disable),b['size'],b['stream']])
                    f.flush()
        os.environ.pop('JPXL_DISABLE_AVX2',None)


if __name__=='__main__':
    configure()
    with tempfile.TemporaryDirectory(dir='.') as d, open('identity.csv','x') as f:
        tmp = Path(d)
        items = sorted(cases(),key=lambda t:t[1]['width']*t[1]['height'])
        assert sum(int(s) for _,_,s in items)==138
        assert sum(int(r['image'] in run.B8 and r['key'].endswith('-95')) for r,_,_ in items)==16
        for i,(r,m,screen) in enumerate(items,1):
            row = check(r,m,screen,tmp)
            if i==1:
                writer = csv.DictWriter(f,list(row),lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if i%30==0 or i==len(items):
                print(i,len(items),flush=True)
        extra(tmp)
        print('verification complete', flush=True)
