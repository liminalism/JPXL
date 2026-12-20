"""Expand the uniform seed arm to all remaining non-routed development cases.

Report only a necessary condition for one-shot coverage. Assume every
untested request can win, including all 120 requests in the sealed split.
"""
import json
import os
from pathlib import Path
import tempfile

import run
from analyze import unpack, save
from capture import records, configure


def expand(effort):
    metadata = {r['name']:r for r in run.rows()}
    reference = list(records(effort+'.jsonl'))
    assert len(reference)==582
    families = sorted(set(metadata[r['image']]['family'] for r in reference))
    assert len(families)==96
    os.environ.update(JPXL_P2_ACCEPT='1',JPXL_P2_SCALE='1.65' if effort=='fast' else '1.45')
    measured=[]
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        for old in reference:
            i,k = old['image'],old['key']
            info = metadata[i]
            assert info['split']=='development'
            if info['family'] in families[::4] or old['trace'].get('routed_candidates'):
                continue
            r=run.run(info,k,Path(tmp),trace=True,known='unscored')
            assert r['rc']==0 and r.get('stream')
            r['trace']=json.loads(r['trace'])
            m=unpack(r,info)
            assert m['internal']>=m['q'] and not m['routed']
            measured.append(m)
    assert len(measured)==378
    save('expansion-'+effort,measured)
    misses=sum(1-m['one'] for m in measured)
    # Classifier and first palette are unchanged. A non-exact first palette
    # always adds a score. Conservatively allow exact-first routes to win.
    routed=sum(bool(r['trace'].get('routed_candidates')) and
               not r['trace']['routed_candidates'][0]['exact'] for r in reference)
    print(effort,len(measured),'misses',misses,'non-exact routes',routed,
          'optimistic wins',702-routed-misses,'required',632,flush=True)


if __name__=='__main__':
    configure('probe')
    assert run.sha('probe')=='636922f39e14f9cdbdf7cd9669074b93891e59acbac93eecf735db1ffb21ec79'
    for effort in ['fast','balanced']:
        expand(effort)
