"""Report guarded coverage and the reach of the paired screens."""
import csv
import numpy as np
import run

run.check()
def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))

for effort,previous in [('fast',501),('balanced',510)]:
    def subset(p):
        return [r for r in read(p+'.csv') if r['effort']==effort]
    routes=subset('routes3')
    guarded=subset('guarded')
    assert len(guarded)==36
    baseline={(r['image'],r['q']):r for r in routes}
    assert len(baseline)==66
    for r in guarded:
        base=baseline[r['image'],r['q']]
        if not int(r['early']):
            assert r['full']==base['base_full']
    all_routes=guarded+[r for r in routes if not int(r['early'])]
    def totals(data):
        return {k:sum(int(r[k]) for r in data) for k in ['one','full','palette','exact']}
    print(effort,totals(all_routes),'ceiling if prior lift on other requests',
          previous+120+totals(all_routes)['one'])
    for split in ['0','1']:
        print('screen',split,totals([r for r in all_routes if r['screen']==split]))
    paired=subset('paired3')
    assert all(int(r['early']) for r in guarded if r['q']=='85')
    ratios=np.array([float(r['ratio']) for r in paired])
    sample=np.random.default_rng(42).choice(ratios,size=(10000,len(ratios)))
    print('route Q85',len(ratios),np.round([np.median(ratios),*np.percentile(np.median(sample,axis=1),[2.5,97.5])],4))
    print('Q85 routing reach',len(paired),'/97')
    for field in ['price','ns']:
        data=subset('cache3')
        single={r['image'] for r in data if r['prices']=='1'}
        results=[]
        for image in sorted(single):
            a,b,c,d=[float(r[field]) for r in data if r['image']==image]
            results.append(np.median([b/a,c/d]))
        print('one price',field,len(single),np.median(results))
