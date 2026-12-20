"""Paired development screen. This is not promotion timing on the full panel."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import run
from analyze import save
from capture import records
from paired import median_ci


def trial(effort, variant, blocks):
    run.check()
    prefix = variant+'-'+effort
    meta = {r['name']:r for r in run.rows()}
    def selected(name):
        return {r['image']:r['stream'] for r in records(name+'.jsonl') if r['key'].endswith('-85')}
    base = selected(effort)
    screen = selected('scored-'+effort)
    flags = {}
    if variant in ('reblur','replan'):
        binary = 'reuse'
        flags['JPXL_P2_'+variant.upper()] = '1'
        screen = {i:base[i] for i in screen}
    else:
        flags['JPXL_P2_ACCEPT']='1'
        if variant == 'lift':
            binary = 'probe'
            flags['JPXL_P2_SCALE'] = '1.65' if effort=='fast' else '1.45'
        elif variant == 'narrow':
            binary = 'narrow'
            flags['JPXL_P2_MARGIN'] = effort
            screen = selected(prefix)
        else:
            raise ValueError(variant)
    families = sorted(set(meta[i]['family'] for i in screen))
    assert len(screen)==25 and len(families)==24
    assert all(meta[i]['split']=='development' for i in screen)
    assert not any(k.startswith('JPXL_') for k in os.environ)
    assert run.sha('p1')=='812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af'
    for name in ['p1', binary]:
        run.PINS[name] = run.sha(name)
    original = run.cmd
    def cmd(*args):
        a = original(*args)
        a[0] = './'+exe
        return a
    run.cmd = cmd
    data=[]
    with tempfile.TemporaryDirectory(dir='.') as tmp, open(prefix+'.timing','x') as log:
        print(json.dumps(dict(host=run.host(), candidate=run.sha(binary), flags=flags)),file=log)
        for image in screen:
            ratios=[]
            for block in range(blocks):
                for pos, side in enumerate('ABBA' if block%2==0 else 'BAAB'):
                    exe = 'p1' if side=='A' else binary
                    if side=='B':
                        os.environ.update(flags)
                    else:
                        for key in flags:
                            os.environ.pop(key,None)
                    health = run.health()
                    assert health['available']>=8*2**30 and not health['swap']
                    expected = (base if side=='A' else screen)[image]
                    r=run.run(meta[image],'q-'+effort+'-85',Path(tmp),4,known=expected)
                    assert r['ok'],(image,variant,r)
                    print(json.dumps(dict(r,block=block,side=side,health=health)),file=log,flush=True)
                    if not pos%2:
                        pair={}
                    pair[side]=r
                    if pos%2:
                        ratio=pair['B']['ns']/pair['A']['ns']
                        ratios.append(ratio)
                        data.append(dict(image=image,effort=effort,variant=variant,
                                         block=block,second=side,ratio=ratio,
                                         base_ns=pair['A']['ns'],trial_ns=pair['B']['ns'],
                                         base_rss=pair['A']['rss'],trial_rss=pair['B']['rss']))
                if len(ratios) in (12,24):
                    lo,mid,hi=median_ci(ratios)
                    if hi-lo<=.10*mid:
                        break
    save(prefix+'-paired',data)
    by_image = {i:np.median([r['ratio'] for r in data if r['image']==i]) for i in screen}
    values = np.array([np.median([v for i,v in by_image.items() if meta[i]['family']==f])
                       for f in families])
    boot=np.random.default_rng(42).choice(values,size=(10000,len(values)))
    print(prefix,len(data),'family median, CI, p95 ratio',np.median(values),
          np.percentile(np.median(boot,axis=1),[2.5,97.5]),np.percentile(values,95),flush=True)


if __name__=='__main__':
    trial(sys.argv[1],sys.argv[2],int(sys.argv[3]))
