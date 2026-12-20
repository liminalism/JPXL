"""Validate the complete one-host experiment after all jobs finish."""
from collections import Counter
from pathlib import Path
import re

from analyze_finalist import cohorts, distribution, identify, read_all, summary
from band_profile import exposed, profile
from finalist import ARMS, configure, panel, records
from repeat_finalist import cap_cases, variants
from time_finalist import report, schedule


def same_table(name, computed):
    actual = records(name+'.csv')
    assert actual==[{k:str(v) for k,v in row.items()} for row in computed], name


def verify(data):
    assert len(data)==756
    same_table('cases',map(identify,data))
    same_table('bands',map(profile,data))
    same_table('causes',(distribution(*c) for c in cohorts(data)))
    same_table('effects',(summary(e,t,p,k) for e,t,p in cohorts(data) for k in ARMS))
    expected = Counter()
    repeats = []
    caps = cap_cases()
    for item,g in zip(panel(),data,strict=True):
        r,_,e,q = item
        a,z,o,u = (g[k] for k in ARMS)
        key = e,r['image'],q
        assert exposed(z)==(key in caps)
        if key in caps:
            alt = caps[key]
            assert alt['first']==z['first'] and alt['first_score']==z['first_score']
            assert alt['anchor']==z['anchor'] and alt['band']==z['full_band']
        for v in (z,o,u):
            assert v['anchor']==z['anchor'] and v['builds']==1
            assert v['first']==(a['first'] if v==z else z['winner'])
        for v in (o,u):
            if v['probes']==1:
                assert v['sha']==z['sha'] and v['internal']==z['internal']
        for v,_,_ in variants(item,g,caps):
            repeats.append({k:v[k] for k in ('effort','image','q','arm','sha','size',
                                             'self_decode','djxl','independent','djxl_internal',
                                             'butteraugli','p3')})
        for tag,trial,other in schedule(item,g):
            for order in ('ABCCBA','BCAACB','CABBAC'):
                for control in ('production',other):
                    expected[(*key,tag,order,control,trial,g[control]['sha'],g[trial]['sha'])] += 1
    same_table('repeat',repeats)
    timings = records('timings.csv')
    assert Counter((r['effort'],r['image'],int(r['q']),r['panel'],r['order'],r['control'],
                    r['trial'],r['a_sha'],r['b_sha']) for r in timings)==expected
    assert all(int(r[k])>0 for r in timings for k in ('a1_ns','a2_ns','b1_ns','b2_ns'))
    same_table('time_summary',report(timings))
    print('verified',len(data),'requests',len(timings),'timing rows',len(repeats),'repeats')


if __name__ == '__main__':
    configure()
    for stem in ('prod','pilot','gates','run','timing','confirm'):
        assert Path(stem+'12.log').read_text(errors='replace').strip().endswith('COMPLETE'),stem
    for stem in ('suite','policy'):
        log = Path(stem+'12.log').read_text(errors='replace')
        runs = re.findall(r'test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored',log)
        assert runs and all(int(f)==0 for _,f,_ in runs) and 'test result: FAILED' not in log
    verify(read_all())
