"""P0 only. Run on a dedicated high-memory Colab CPU runtime, from /content."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess as sp
import tempfile
import time

import cv2
import numpy as np
import psutil

PINS = {
    "jp": "b4e9b5a40d5c716c6c43662f291255800d349d6b8b40c6bab3ac737fa57538ee",
    "cjxl": "72507a42afbe1d7b9e37a53a214d8e71a2038e7dcc4a20ad23e253f061b744bd",
    "djxl": "fb071a5262348c47f40da2996d7a786eef606dcdb4bfed05d587813fba4de470",
    "jpxl-score.bin": "9c2034a8b6af22bd8eece60f467df37185f50328bf2c3b0ba889a35b7c01a1e8",
}
BPP = (.25, .5, .75, 1., 1.5, 2., 3.)
Q = (50, 65, 75, 85, 90, 95)
D = (.5, .75, 1., 1.5, 2., 3., 5., 8.)
A9 = 'nat_cafe nat_bike nat_seascape diff_madonnina diff_noise edge_arch_1024 edge_highcontrast_1024 edge_text_on_flat_1024 ui_patches'.split()
B8 = 'nat_cafe nat_bike nat_seascape diff_madonnina edge_arch_1024 edge_highcontrast_1024 ui_patches diag_flowchart'.split()
# Each anchor has one primary setting, fixed before measuring the cross-encoder timings.
PANEL = {
    'nat_cafe':'q-fast-85', 'nat_crowns':'q-balanced-85',
    'nat_arbeiterstadt':'b-fast-1.0', 'diff_noise':'b-balanced-1.0',
    'edge_text_on_flat_1024':'b-fast-0.5', 'ui_patches':'b-balanced-1.0',
    'diag_flowchart':'q-balanced-85', 'edge_highcontrast_1024':'q-fast-85',
    'gray_gradient':'m-1', 'rgba16_transparent_rgb':'m-7',
    'rgb16_native_grad':'m-1', 'rgb16_expanded_ui':'m-7',
    'spectrum':'q-fast-85', 'ramp':'b-balanced-1.0',
    # Supplemental, first development item in each additional source collection.
    'art_03_555fe4b9':'m-1', 'daisy_00':'m-1',
}

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def check():
    assert Path.cwd() == Path('/content') and 'COLAB_RELEASE_TAG' in os.environ
    assert psutil.virtual_memory().total >= 45 * 2**30
    assert Path('/sys/fs/cgroup/cpu.max').read_text().startswith('max ')
    assert len({Path(f'/sys/devices/system/cpu/cpu{i}/topology/core_id').read_text() for i in range(4)}) == 4
    for key, digest in PINS.items():
        if sha(key) != digest:
            raise RuntimeError('Hash mismatch for '+key)
    cv2.setNumThreads(1)

def host():
    return dict(cpu=sp.getoutput("grep -m1 'model name' /proc/cpuinfo"),
                topology=sp.getoutput('lscpu -e=CPU,CORE,SOCKET'), platform=platform.platform(),
                kernel=platform.release(), binaries=PINS, cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text(),
                policy=sp.getoutput('cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),
                ram=psutil.virtual_memory().total, host=platform.node(), cache='warm file cache, new process',
                start=time.time(), tasks=sp.getoutput("ps -eo comm,pcpu --sort=-pcpu | head -12"))

def health():
    vm=psutil.virtual_memory()
    return dict(load=os.getloadavg(), available=vm.available, swap=psutil.swap_memory().used,
                steal=getattr(psutil.cpu_times(),'steal',0), timestamp=time.time())

def invoke(args, threads, env=None):
    with tempfile.TemporaryFile() as log:
        # Exclude hashing, file preparation and checking from the wall sample.
        if sha(args[0]) != PINS[Path(args[0]).name]:
            raise RuntimeError('changed binary')
        os.sched_setaffinity(0,range(threads))
        start=time.perf_counter_ns()
        with sp.Popen(args, stdout=log, stderr=sp.STDOUT, env=env) as child:
            _, status, usage = os.wait4(child.pid,0)
            wall=time.perf_counter_ns()-start
            child.returncode=os.waitstatus_to_exitcode(status)
        os.sched_setaffinity(0,range(4))
        log.seek(0)
        return dict(ns=wall,rss=usage.ru_maxrss,rc=child.returncode,
                    cpu=usage.ru_utime+usage.ru_stime,log=log.read().decode(errors='replace')[-5000:])

def cmd(src,out,key,t):
    k,*v=key.split('-')
    if k=='c':
        return ['./cjxl',src,out,'-d',v[1],'-e',v[0],f'--num_threads={t}']
    opts=[] if k=='m' else ['--quality' if k=='q' else '--bpp',v[1]]
    return ['./jp','encode','--threads',str(t),'--effort',v[0],*opts,src,out]

def decode(out,dest,own):
    dest.unlink(missing_ok=True)
    args=['./jp','decode',out,dest] if own else ['./djxl',out,dest,'--num_threads=4']
    r=invoke(args,4)
    if r['rc'] or not dest.exists():
        raise ValueError(r['log'][:350])
    return sha(dest)

def score(src,dec):
    result=invoke(['./jpxl-score.bin','compare',src,dec],4)
    if result['rc']:
        raise ValueError(result['log'][:350])
    m={}
    for word in result['log'].split():
        if '=' in word:
            k,v=word.split('=',1)
            try:
                f=float(v)
                m[k]=f if np.isfinite(f) else v
            except ValueError:
                m[k]=v
    if not isinstance(m.get('ssimulacra2'),float):
        raise ValueError(result['log'][:350])
    return m

def run(row,key,tmp,t=4,trace=False,known=None):
    src=Path(row['path'])
    assert sha(src)==row['sha256']
    out=tmp/'out.jxl'
    out.unlink(missing_ok=True)
    tr=tmp/'trace.jsonl'
    tr.unlink(missing_ok=True)
    env=dict(os.environ,JPXL_RATE_TRACE='1',JPXL_QUALITY_TRACE=str(tr)) if trace else None
    result=invoke(cmd(src,out,key,t),t,env)
    result.update(image=row['name'],key=key,threads=t,ok=False)
    if result['rc'] or not out.exists():
        return result
    result.update(stream=sha(out),size=out.stat().st_size)
    if trace and tr.exists():
        result['trace']=tr.read_text()
    if not trace:
        result['log']=' '.join(s for s in result['log'].splitlines() if 'quality_target=' in s or 'controller:' in s)
    if known is not None:
        result['ok']=known==result['stream']
        return result
    lossless=key.startswith('m-') or key.endswith('-0')
    dec=tmp/('decoded'+src.suffix)
    try:
        for own in (True,False):
            name='self' if own else 'oracle'
            result[name]=decode(out,dec,own)
            if lossless:
                a=cv2.imread(str(src),cv2.IMREAD_UNCHANGED)
                b=cv2.imread(str(dec),cv2.IMREAD_UNCHANGED)
                if a is None or b is None or a.dtype!=b.dtype or not np.array_equal(a,b):
                    raise ValueError(name+' sample mismatch')
        if not lossless:
            result['metrics']=score(src,dec)
        if key.startswith('b-'):
            result['cap']=int(row['width']*row['height']*float(key.split('-')[-1])/8)
            result['over']=result['size']>result['cap']
        result['ok']=True
    except (ValueError, OSError) as exc:
        result['error']=str(exc)
    return result

def keys(kind):
    if kind=='lossless':
        return [f'm-{i}' for i in range(1,10)]+[f'c-{e}-0' for e in (7,3,5,9)]
    return ([f'{k}-{e}-{v}' for k,grid in [('b',BPP),('q',Q)] for e in ['fast','balanced'] for v in grid]
            +[f'c-{e}-{d}' for e in (7,3,5,9) for d in D])

def rows():
    return json.loads(Path('p0.json').read_text())['images']

def grid(kind,images,dest,trace=False):
    done=set()
    if dest.exists():
        for line in dest.read_text().splitlines():
            r=json.loads(line)
            done.add((r['image'],r['key']))
    with tempfile.TemporaryDirectory(dir='.') as d, dest.open('a') as f:
        for row in images:
            for key in keys(kind):
                if (row['name'],key) in done or (trace and key.startswith('c-')):
                    continue
                r=run(row,key,Path(d),trace=trace)
                r.update(health())
                print(json.dumps(r,separators=(',',':')),file=f,flush=True)
            print(time.ctime(),kind,row['name'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=('lossy','lossless'))
    parser.add_argument('label')
    parser.add_argument('--trace',action='store_true')
    parser.add_argument('--names',nargs='*')
    a=parser.parse_args()
    check()
    Path(a.label+'.host').write_text(json.dumps(host()))
    selected=[r for r in rows() if a.kind in r['tracks'] and (not a.names or r['name'] in a.names)]
    assert selected
    grid(a.kind,selected,Path(a.label+'.jsonl'),a.trace)
