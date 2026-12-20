"""Reduce development measurements on the high-memory session."""
import csv
from collections import defaultdict
import sys
import numpy as np
import run
from summarize import bd

run.check()
def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))
def save(name,rows):
    with open(name,'w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def routing():
    data=read('routes3.csv')
    assert len(data)==132
    rows=[]
    for effort in ['fast','balanced']:
        by=defaultdict(list)
        for r in data:
            if r['effort']==effort:
                by[r['image']].append(r)
        for i,g in by.items():
            assert len(g)==6
            def points(size,score):
                return [(int(r[size]),float(r[score])) for r in g]
            rate,why=bd(points('size','score'),points('base_bytes','base_score'))
            row=dict(effort=effort,image=i,screen=g[0]['screen'],bd_pct=rate,domain=str(why),
                     changed=sum(1-int(r['same']) for r in g),one=sum(int(r['one']) for r in g),
                     early=sum(int(r['early']) for r in g),
                     full=sum(int(r['full']) for r in g),base_full=sum(int(r['base_full']) for r in g),
                     shortcuts=sum(int(r['exact']) for r in g),
                     max_ratio=max(int(r['size'])/int(r['base_bytes']) for r in g),
                     min_delta=min(float(r['score'])-float(r['base_score']) for r in g),
                     misses=sum(float(r['score'])<int(r['q']) for r in g),
                     base_misses=sum(float(r['base_score'])<int(r['q']) for r in g))
            rows.append(row)
            if row['changed']:print(i,effort,row['changed'],rate,row['max_ratio'],row['min_delta'])
        for screen in ['0','1']:
            g=[r for r in rows if r['effort']==effort and r['screen']==screen]
            print(effort,screen,{k:sum(r[k] for r in g) for k in list(g[0])[5:11]+['misses','base_misses']})
    save('route-summary.csv',rows)

def costs():
    d=read('cache3.csv')
    assert len(d)==200
    out=[]
    for e in ['fast','balanced']:
        by=defaultdict(list)
        for r in d:
            if r['effort']==e:
                by[r['image']].append(r)
        for key in ['ns','price','entropy','emit','plan','render']:
            ratios=defaultdict(list)
            for i,g in by.items():
                assert ''.join(r['arm'] for r in g)=='ABBA' and len({r['sha'] for r in g})==1
                a,b,c,f=[int(r[key]) for r in g]
                if a and f:
                    ratios[g[0]['family']].append(np.median([b/a,c/f]))
            v=[np.median(vs) for vs in ratios.values()]
            lo,hi=np.percentile(np.median(np.random.default_rng(42).choice(v,size=(10000,len(v))),axis=1),[2.5,97.5])
            out.append(dict(effort=e,field=key,families=len(v),ratio=np.median(v),low=lo,high=hi))
            print(e,key,len(v),np.round([np.median(v),lo,hi],4))
    save('cost-summary.csv',out)

if __name__=='__main__':
    routing()
    if 'cost' in sys.argv:
        costs()
