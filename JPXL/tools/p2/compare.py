"""Compare one development or acceptance run to its complete P1 reference."""
from collections import defaultdict
import statistics as st
import sys
import numpy as np

import run
from analyze import save, unpack
from capture import records
from summarize import bd


def report(effort, trial, baseline):
    run.check()
    info = {r['name']:r for r in run.rows()}
    old = {(r['image'],r['key']): r for r in records(baseline+'.jsonl')}
    new = list(records(trial+'.jsonl'))
    compare = []
    curves = defaultdict(list)
    for r in new:
        i,k = r['image'],r['key']
        if not k.startswith('q-'+effort+'-'):
            continue
        a=unpack(old[i,k],info[i])
        b=unpack(r,info[i])
        assert r['ok'] and b['internal']>=b['q']
        row=dict(image=i,family=b['family'],split=b['split'],q=b['q'], base=a['size'],size=b['size'],
                 bytes_ratio=b['size']/a['size'],internal_delta=b['internal']-a['internal'],
                 wall_ratio=b['wall_ms']/a['wall_ms'],wall_ms=b['wall_ms'],rss=b['rss_kib'],
                 base_full=a['full'],full=b['full'],routed=b['routed'],rescue=b['rescue'],
                 one=b['one'],shortcut=b['shortcut'],changed=int(b['hash']!=a['hash']),
                 below=b['below'],deficit=b['deficit'],independent_delta=None)
        if 'metrics' in r:
            row['independent_delta']=b['independent']-a['independent']
        compare.append(row)
        curves[i].append((a,b))
    save(trial+'-diff',compare)
    for label,group in [('all',compare),('85',[r for r in compare if r['q']==85])]:
        if not group: continue
        def median(key):
            return round(st.median(r[key] for r in group),4)
        print(label,len(group),'one',sum(r['one'] for r in group),'mean',round(st.mean(r['full'] for r in group),3),
              'routes',sum(r['routed'] for r in group),'rescue',sum(r['rescue'] for r in group),
              'bytes',median('bytes_ratio'),'delta',median('internal_delta'),'time',median('wall_ratio'),
              'below',sum(r['below'] for r in group) if group[0]['below'] is not None else '-',
              'min',min(r['independent_delta'] for r in group) if group[0]['independent_delta'] is not None else '-')
    for score in ['internal','independent']:
        rates=defaultdict(list)
        for i, pairs in curves.items():
            if len(pairs)!=6 or pairs[0][1][score] is None:
                continue
            def pts(j):
                return [(p[j]['size'],p[j][score]) for p in pairs]
            value,_=bd(pts(1),pts(0))
            if value is not None:
                rates[info[i]['family']].append(value)
        if rates:
            print(score,len(rates),np.round(np.percentile([st.median(v) for v in rates.values()],[10,50,90]),4))


if __name__=='__main__':
    report(*sys.argv[1:])
