"""Development screens by family and quality target, never on holdout."""
from collections import defaultdict
import csv
import numpy as np
import sys
from summarize import bd
import run

def save(name,rows):
    with open(name+'.csv','w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def report(mode):
    data=list(csv.DictReader(open(mode+'.csv')))
    assert len(data)==276
    summary=[]
    curves=[]
    for e in ('fast','balanced'):
        rows=[r for r in data if r['effort']==e]
        fam=defaultdict(list)
        for image in sorted({r['image'] for r in rows}):
            g=[r for r in rows if r['image']==image]
            assert len(g)==6
            def pts(p):
                return [(int(x[p+'size']),float(x[p+'score'])) for x in g]
            rate,support=bd(pts(''),pts('base_'))
            family=g[0]['family']
            if rate is not None: fam[family].append(rate)
            curves.append(dict(effort=e,image=image,family=family,bd_pct=rate,support=support))
        for q in ['all','50','65','75','85','90','95']:
            g=[r for r in rows if q=='all' or r['q']==q]
            def col(field):
                return np.array([float(r[field]) for r in g])
            def error(field):
                return col(field)-col('q')
            x=dict(effort=e,q=q,n=len(g),base_one=sum(col('base_one')),one=sum(col('one')),
                   base_full=np.mean(col('base_full')),full=np.mean(col('full')),
                   prices=sum(col('prices')),rescue=sum(col('rescue')),
                   base_miss=sum(error('base_score')<0),miss=sum(error('score')<0),
                   worst=max(0,-min(error('score'))),delta_min=min(col('score')-col('base_score')),
                   internal_miss=sum(error('internal')<0),bytes_ratio=np.median(col('size')/col('base_size')),
                   base_abs=np.median(abs(error('base_first'))),trial_abs=np.median(abs(error('first'))),
                   first_under=sum(error('first')<0),pilot_us=np.median(col('us')),pilot_p95=np.percentile(col('us'),95),
                   families=len(fam) if q=='all' else '',bd_pct=np.median([np.median(r) for r in fam.values()]) if q=='all' else '')
            summary.append(x)
            if q=='all':
                print(mode,e,*[f'{k}={float(v):.4f}' for k,v in x.items() if k not in ('effort','q')])
    save('stats-'+mode,summary)
    save('curves-'+mode,curves)

run.check()
for name in sys.argv[1:]:
    report(name)
