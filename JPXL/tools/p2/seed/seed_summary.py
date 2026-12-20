"""Aggregate by family. No reuse of held-out measurements."""
from collections import defaultdict
import csv
import sys
import numpy as np
from summarize import bd
import run

run.check()

def save(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def summarize(mode):
    with open('trial-'+mode+'.csv') as f:
        data=list(csv.DictReader(f))
    result=[]
    curves=[]
    for effort in ('fast','balanced'):
        rows=[r for r in data if r['effort']==effort]
        groups=defaultdict(list)
        for r in rows:
            groups[r['image']].append(r)
        assert len(groups)==23
        if mode=='guide':
            for field in ['first_render','first_score','ns']:
                families=defaultdict(list)
                for g in groups.values():
                    assert ''.join(r['arm'] for r in g)=='ABBABAAB'
                    pairs=[]
                    for i in range(0,8,2):
                        x={r['arm']:float(r[field]) for r in g[i:i+2]}
                        if x['A']>0:
                            pairs.append(x['B']/x['A'])
                    if pairs:
                        families[g[0]['family']].append(np.median(pairs))
                values=[np.median(v) for v in families.values()]
                samples=np.random.default_rng(42).choice(values,size=(10000,len(values)))
                lo,hi=np.percentile(np.median(samples,axis=1),[2.5,97.5])
                result.append(dict(effort=effort,field=field,n=len(values),median=np.median(values),lo=lo,hi=hi))
            continue
        rates=defaultdict(list)
        for image,g in groups.items():
            assert len(g)==6
            def points(prefix):
                return [(int(r[prefix+'size']),float(r[prefix+'score'])) for r in g]
            rate,domain=bd(points(''),points('base_'))
            fam=g[0]['family']
            if rate is not None:
                rates[fam].append(rate)
            curves.append(dict(effort=effort,image=image,family=fam,bd_pct=rate,domain=domain))
        for q in ['all','85','95']:
            selected=[r for r in rows if q=='all' or r['q']==q]
            def total(key):
                return sum(int(r[key]) for r in selected)
            def missed(key):
                return sum(float(r[key])<int(r['q']) for r in selected)
            result.append(dict(effort=effort,q=q,n=len(selected),base_one=total('base_one'),
                one=total('one'),mean=total('full')/len(selected),rescues=total('rescue'),
                base_miss=missed('base_score'),miss=missed('score'),
                max_deficit=max(max(0,int(r['q'])-float(r['score'])) for r in selected),
                min_delta=min(float(r['score'])-float(r['base_score']) for r in selected),
                median_bytes=np.median([int(r['size'])/int(r['base_size']) for r in selected]),
                families=len(rates) if q=='all' else None,
                bd_pct=np.median([np.median(v) for v in rates.values()]) if q=='all' else None))
    save('summary-'+mode+'.csv',result)
    if curves:
        save('curves-'+mode+'.csv',curves)

for arg in sys.argv[1:]:
    summarize(arg)
