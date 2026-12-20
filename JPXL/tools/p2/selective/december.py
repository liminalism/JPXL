"""Q95 control including routes, outside timing and model fitting."""
import csv
import json
import os
from pathlib import Path
import tempfile

import run
from analyze import unpack
from capture import configure, records

configure('selectpilot')
os.environ['P2_DIST'] = '1'
meta = {m['name']: m for m in run.rows() if m['split']=='development'}
assert len(run.B8)==8 and set(run.B8) <= meta.keys()
with tempfile.TemporaryDirectory(dir='.') as d, open('december95.csv','x') as f:
    writer = csv.writer(f,lineterminator='\n')
    writer.writerow('effort image full routed internal independent miss sha'.split())
    for e in ('fast','balanced'):
        n = misses = 0
        for base in records(e+'.jsonl'):
            name = base['image']
            if name not in run.B8 or not base['key'].endswith('-95'):
                continue
            out = run.run(meta[name],base['key'],Path(d),trace=True,known=base['stream'])
            assert out['ok'] and 'select ' not in out['log'], (name, e)
            out['trace'] = json.loads(out['trace'])
            out['metrics'] = base['metrics']
            m = unpack(out,meta[name])
            assert m['internal'] == unpack(base,meta[name])['internal'] >= 95
            writer.writerow([e,name,m['full'],m['routed'],m['internal'],m['independent'],m['below'],out['stream']])
            f.flush()
            n += 1
            misses += m['below']
        assert n==8
        print(e,n,misses,flush=True)
