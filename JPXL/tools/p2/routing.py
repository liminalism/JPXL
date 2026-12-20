"""Counterfactual routing opportunities from P1 traces. Never select a policy."""
import run
from analyze import save, unpack
from capture import records

run.check()
meta={r['name']:r for r in run.rows()}
output=[]
for effort in ('fast','balanced'):
    for r in records(effort+'.jsonl'):
        info=meta[r['image']]
        assert info['split']=='development'
        t=r['trace']
        attempts=t.get('routed_candidates')
        if not attempts:
            continue
        first=attempts[0]
        m=unpack(r,info)
        same=(first['bytes']==r['size'] and not first['pruned'] and
              r['size']<t['final_exact_bytes'] and abs(m['internal']-first['score'])<1e-8)
        output.append(dict(effort=effort,image=r['image'],family=info['family'],q=m['q'],
                           exact=first['exact'],palette=first['k'],first_score=first['score'],
                           first_size=first['bytes'],vardct_size=t['final_exact_bytes'],
                           winner_size=r['size'],winner_score=m['internal'],
                           first_match=int(same and not first['exact']),scores=m['full']))
    group=[m for m in output if m['effort']==effort]
    print(effort,'routed',len(group),'first exact',sum(m['exact'] for m in group),
          'first matches winner',sum(m['first_match'] for m in group),
          'full',sum(m['scores'] for m in group))
save('routing',output)
