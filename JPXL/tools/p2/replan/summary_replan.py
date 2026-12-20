"""Summarize only completed same-host runs, with families as sampling units."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

import run
from cases import SMALL


def read(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with open(name+'.csv','w') as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def interval(by_family):
    v = [np.median(x) for x in by_family.values()]
    samples = np.random.default_rng(42).choice(v,size=(10000,len(v)))
    lo, hi = np.percentile(np.median(samples,axis=1),[2.5,97.5])
    return dict(families=len(v),ratio=np.median(v),low=lo,high=hi)


def wall(label, rows):
    groups = defaultdict(list)
    a,b = [],[]
    for r in rows:
        a1,a2,b1,b2 = (int(r[k+'_ns'])/1e6 for k in ('a1','a2','b1','b2'))
        groups[r['family'],r['image'],r['q']].extend([b1/a1,b2/a2])
        a.extend([a1,a2])
        b.extend([b1,b2])
    images = defaultdict(list)
    for (fam,image,q),ratios in groups.items():
        images[fam,image].append(np.median(ratios))
    families = defaultdict(list)
    for (fam,image),ratios in images.items():
        families[fam].append(np.median(ratios))
    return dict(panel=label,requests=len(groups),blocks=len(rows),**interval(families),
                control_ms=np.median(a),trial_ms=np.median(b),
                control_p95_ms=np.percentile(a,95),trial_p95_ms=np.percentile(b,95),
                control_peak_kib=max(int(r['a_peak_kib']) for r in rows),
                trial_peak_kib=max(int(r['b_peak_kib']) for r in rows))


def paired():
    data = read('paired')
    a = [r for r in data if r['control']=='cursor']
    p1 = [r for r in data if r['control']=='p1']
    assert len(a)==333 and len(p1)==23
    screen = [r for r in a if int(r['screen'])]
    small = [r for r in screen if int(r['area'])<SMALL]
    assert len(small)==216
    rows = [wall('small_screen',small),
            wall('small_reused',[r for r in small if int(r['reused'])]),
            wall('small_no_reuse',[r for r in small if not int(r['reused'])]),
            wall('small_q85_development',[r for r in a if int(r['area'])<SMALL and r['q']=='85']),
            wall('screen_q85',[r for r in screen if r['q']=='85']),
            wall('large_q85',[r for r in screen if int(r['area'])>=SMALL]),
            wall('p1_screen_q85',p1)]
    if Path('repeat.csv').is_file():
        repeat = read('repeat')
        expected = {(r['image'],r['sha'],order) for r in p1 for order in ('ABBA','BAAB')}
        assert len(repeat)==len(expected)==46
        assert all(r['q']=='85' and r['control']=='cursor' for r in repeat)
        assert {(r['image'],r['sha'],r['order']) for r in repeat} == expected
        rows.append(wall('repeat_screen_q85', repeat))
        rows.append(wall('repeat_large_q85', [r for r in repeat if int(r['area'])>=SMALL]))
    save('wall',rows)
    for row in rows:
        print(row['panel'],row['requests'],row['families'],*(round(row[x],4) for x in
              ('ratio','low','high','control_p95_ms','trial_p95_ms')))


def stages():
    rows = []
    for name in ('phase0','phase1'):
        data = read(name)
        assert len(data)==251
        for reuse in ('0','1'):
            panel = [r for r in data if int(r['area'])<SMALL and r['reused']==reuse]
            assert len(panel)==(136 if reuse=='1' else 108)
            values = {field:np.median([int(r[field]) for r in panel])
                      for field in ('tables','setup_ns','hf_ns','structure_ns','quant_ns','assemble_ns','total_ns')}
            rows.append(dict(binary=name,reused=reuse,n=len(panel),**values))
    save('phase_summary',rows)
    prices = read('reprice')
    assert len(prices)==450
    ratios = defaultdict(list)
    for r in prices:
        ratios[r['family']].append(int(r['trial_ns'])/int(r['control_ns']))
    print('fit median paired by family',interval(ratios))
    for name in ('control','trial'):
        plan = np.array([int(r[name+'_ns'])/1e6 for r in prices])
        render = np.array([int(r[name+'_render_ms'])+.5 for r in prices])
        print(name,len(prices),np.median(plan),np.percentile(plan,95),sum(plan)/(sum(plan)+sum(render)))


def identity():
    items = read('identity')
    rows = [r for r in items if r['screen']=='1']
    assert len(items)==151 and len(rows)==138 and len(read('extra'))==18
    assert all(float(r['internal'])>=int(r['q']) for r in items)
    for label,panel in [('screen',rows),('q95',[r for r in rows if r['q']=='95']),
                        ('December',[r for r in items if r['december']=='1'])]:
        print(label,len(panel),'one',sum(int(r['one']) for r in panel),'full',sum(int(r['full']) for r in panel),
              'miss',sum(float(r['independent'])<int(r['q']) for r in panel))


if __name__=='__main__':
    run.check()
    paired()
    stages()
    identity()
