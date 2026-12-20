"""Run once per arm on high-memory Colab. Keep prior development screen fixed."""
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import run
from train import split
from analyze import unpack
from capture import configure

mode,binary=sys.argv[1:]
configure(binary)
os.environ.update(P2_DIST='1',P2_RISK='0.55')
if mode=='combined':
    os.environ.update(P2_DRIFT='1',P2_CACHE='1',P2_ROUTE='1')

with open(mode+'.csv','x') as f,tempfile.TemporaryDirectory(dir='.') as td:
    for e in ['fast','balanced']:
        shutil.copyfile('weights-'+e,'weights')
        for r,info,screen in split(e):
            if not screen: continue
            base=unpack(r,info)
            out=run.run(info,r['key'],Path(td),trace=True)
            assert out['ok'],(r['image'],out['log'])
            t=out['trace']=json.loads(out['trace'])
            m=unpack(out,info)
            assert m['internal']>=m['q'] and not m['routed']
            timing=next(l for l in out['log'].splitlines() if l.startswith('retarget '))
            _,us,beta,sigma,step,drift=timing.split()
            row=dict(effort=e,image=r['image'],family=info['family'],q=m['q'],ns=out['ns'],rss=out['rss'],
                     us=us,beta=beta,sigma=sigma,step=step,drift=drift,
                     base_size=base['size'],size=m['size'],base_score=base['independent'],score=m['independent'],
                     base_first=base['first'],first=m['first'],internal=m['internal'],
                     base_one=base['one'],one=m['one'],base_full=base['full'],full=m['full'],
                     prices=m['prices'],rescue=m['rescue'],sha=out['stream'])
            if not f.tell():
                w=csv.DictWriter(f,list(row),lineterminator='\n')
                w.writeheader()
            w.writerow(row)
            f.flush()
        print(e,'done',flush=True)
