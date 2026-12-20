"""Complete the single-probe bound by replaying first-exact routes."""
import csv
import json
import os
from pathlib import Path
import tempfile

import run
from analyze import save, unpack
from capture import configure, records


def coverage(effort):
    meta={r['name']:r for r in run.rows()}
    baseline=list(records(effort+'.jsonl'))
    families=sorted(set(meta[r['image']]['family'] for r in baseline))
    first_exact=[]
    blocked=[]
    for r in baseline:
        assert meta[r['image']]['split']=='development'
        route=r['trace'].get('routed_candidates')
        if route:
            (first_exact if route[0]['exact'] else blocked).append(r)
    os.environ.update(JPXL_P2_ACCEPT='1',JPXL_P2_SCALE='1.65' if effort=='fast' else '1.45')
    trials=[]
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        for r in first_exact:
            i,k=r['image'],r['key']
            assert meta[i]['family'] not in families[::4]
            result=run.run(meta[i],k,Path(tmp),trace=True,known='unscored')
            assert result['rc']==0 and result.get('stream')
            result['trace']=json.loads(result['trace'])
            trials.append(unpack(result,meta[i]))
    assert len(blocked)==60 and len(trials)==6
    assert all(m['internal']>=m['q'] for m in trials)
    save('exact-'+effort,trials)
    screen=[unpack(r,meta[r['image']]) for r in records('scored-'+effort+'.jsonl')]
    with open('expansion-'+effort+'.csv') as f:
        other=list(csv.DictReader(f))
    measured=trials+screen+other
    keys={(r['image'],int(r['q'])) for r in measured}
    skipped={(r['image'],int(r['key'][-2:])) for r in blocked}-keys
    assert len(keys)==len(measured)==534 and len(skipped)==48
    assert keys | skipped == {(r['image'],int(r['key'][-2:])) for r in baseline}
    wins=sum(int(m['one']) for m in measured)
    print(effort,'exact shortcuts',sum(m['shortcut'] for m in trials),'wins',wins,
          'ceiling',wins+120,'required',632,flush=True)


if __name__=='__main__':
    configure('probe')
    assert run.sha('probe')=='636922f39e14f9cdbdf7cd9669074b93891e59acbac93eecf735db1ffb21ec79'
    for effort in ['fast','balanced']:
        coverage(effort)
