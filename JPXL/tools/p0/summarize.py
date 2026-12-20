"""Recompute the P0 tables from captured rows on a high-memory Colab host."""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import statistics as stats

import numpy as np
from scipy.interpolate import PchipInterpolator

from run import A9, B8, PANEL, check, keys, rows, sha
from supplement import NAMES

def read(path):
    if not Path(path).exists():
        return []
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]

def write(name,obj):
    Path(name+'.json').write_text(json.dumps(obj,sort_keys=True,allow_nan=False,indent=1)+'\n')

def curve(points):
    result=[]
    for size,score in sorted(points,key=lambda p:(p[0],-p[1])):
        if not result or (size>result[-1][0] and score>result[-1][1]):
            result.append((size,score))
    return result

def bd(test,ref,legacy=False):
    a,b=curve(test),curve(ref)
    if min(len(a),len(b))<4:
        return None,f'usable points {len(a)}/{len(b)}'
    low=max(a[0][1],b[0][1])
    high=min(a[-1][1],b[-1][1])
    if high<=low:
        return None,'no overlap'
    def avg(c):
        size,q=zip(*c)
        interp=PchipInterpolator(q,np.log(size),extrapolate=False)
        if legacy:
            x=np.linspace(low,high,200)
            return np.trapezoid(interp(x),x)/(high-low)
        return interp.integrate(low,high)/(high-low)
    return 100*math.expm1(avg(a)-avg(b)),[low,high]

def archived():
    raw=read('old_v2.jsonl')+read('old_a.jsonl')
    def pts(im,enc):
        return [(r['actual_bpp'],r['metrics']['ssimulacra2']) for r in raw
                if r['image']==im and r['encoder']==enc and r.get('score_ok') and r['status']=='ok']
    for eff,target in [('fast',11.23),('balanced',-.62)]:
        v=stats.median(bd(pts(i,'jpxl-v2-'+eff),pts(i,'cjxl-e7'),True)[0] for i in A9)
        print('December replay',eff,v,flush=True)
        assert abs(v-target)<=.05

def distribution(data):
    if not data:
        return {}
    a=np.array(list(data.values()))
    med=np.median(a)
    draws=np.random.default_rng(42).choice(a,(2000,len(a)))
    return dict(n=len(a),median=float(med),mean=float(a.mean()),p95=float(np.percentile(a,95)),
                worst=max(data.items(),key=lambda p:p[1]),wins=int((a<0).sum()),
                ci=np.percentile(np.median(draws,axis=1),[2.5,97.5]).tolist())

def by_group(info,v,logratio=False):
    groups=defaultdict(lambda:defaultdict(list))
    for name,val in v.items():
        r=info[name]
        for g in ('all',r['split'],r['class']):
            groups[g][r['family']].append(val)
    result={}
    for g,families in groups.items():
        vals={f:stats.median(vs) for f,vs in families.items()}
        s=distribution(vals)
        if logratio:
            draws=np.random.default_rng(42).choice(list(vals.values()),(2000,len(vals)))
            result[g]=dict(n=s['n'],ratio=math.exp(s['mean']),
                           ci=np.exp(np.percentile(draws.mean(axis=1),[2.5,97.5])).tolist(),
                           p95=math.exp(s['p95']),worst=[s['worst'][0],math.exp(s['worst'][1])])
        else:
            result[g]=s
    return result

def diag_stats(data):
    def values(k):
        return np.array([r[k] for r in data])
    if not data:
        return {}
    ns=values('ns')
    return dict(n=len(data),min_ms=float(ns.min()/1e6),median_ms=float(np.median(ns)/1e6),
                mad_ms=float(np.median(abs(ns-np.median(ns)))/1e6),
                p95_ms=float(np.percentile(ns,95)/1e6),rss_mib=float(np.median(values('rss'))/1024))

def audit(kind,info):
    records=read(kind+'.jsonl')
    expected={(n,k) for n,x in info.items() if kind in x['tracks'] for k in keys(kind)}
    indexed={}
    failures=[]
    for r in records:
        pair=(r['image'],r['key'])
        if pair in indexed or pair not in expected:
            raise ValueError(('unexpected or duplicated',pair))
        indexed[pair]=r
        if not r['ok'] or r['available']<8*2**30 or r['swap']:
            failures.append([*pair,r.get('error',r['log'][:200])])
        else:
            assert all(len(r[k])==64 for k in ('self','oracle','stream'))
    missing=sorted(expected-indexed.keys())
    write(kind+'-audit',dict(expected=len(expected),rows=len(records),failures=failures,missing=missing,
                              sha256=sha(kind+'.jsonl')))
    print(kind,'planned',len(expected),'observed',len(indexed),'missing',len(missing),'failures',len(failures))
    return {(n,k):r for (n,k),r in indexed.items() if r['ok'] and r['available']>=8*2**30 and not r['swap']}

def lossless(info,data):
    result={}
    for i in range(1,10):
        for e in (3,5,7,9):
            ratios={}
            for name in info:
                a=data.get((name,f'm-{i}'))
                b=data.get((name,f'c-{e}-0'))
                if a and b:
                    ratios[name]=math.log(a['size']/b['size'])
            result[f'{i}-{e}']=by_group(info,ratios,True)
            legacy={n:v for n,v in ratios.items() if not info[n]['path'].startswith('extra/')}
            if legacy:
                result[f'{i}-{e}']['E19']=dict(n=len(legacy),ratio=math.exp(stats.mean(legacy.values())))
    write('lossless-results',result)

def supplemental_classes(info,primary):
    extra=read('supplement.jsonl')
    expected={(name,k) for name in NAMES for k in keys('lossless')}
    found={(r['image'],r['key']) for r in extra}
    assert len(found)==len(extra) and found<=expected
    usable={(r['image'],r['key']):r for r in extra
            if r['ok'] and r['available']>=8*2**30 and not r['swap']}
    data={**primary,**usable}
    result={}
    for i in range(1,10):
        for e in (3,5,7,9):
            ratios={n:math.log(data[n,f'm-{i}']['size']/data[n,f'c-{e}-0']['size'])
                    for n in info if (n,f'm-{i}') in data and (n,f'c-{e}-0') in data}
            stats_by_class=by_group(info,ratios,True)
            result[f'{i}-{e}']={k:v for k,v in stats_by_class.items()
                                if k in ('diagram','edge_flat','difficult_photo')}
    write('class-supplement',dict(missing=sorted(expected-found),failed=sorted(found-usable.keys()),
                                  results=result))

def lossy(info,data):
    result={}
    details={}
    candidates=[n for n,r in info.items() if 'lossy' in r['tracks']]
    for mode in ('b-fast','b-balanced','q-fast','q-balanced'):
        def rows_for(im,prefix):
            return [data[im,k] for k in keys('lossy') if k.startswith(prefix+'-') and (im,k) in data]
        cases=[r for n in candidates for r in rows_for(n,mode)]
        gates={'count':len(cases)}
        if mode.startswith('q'):
            for label,imset in [('B8',B8),('all',candidates)]:
                cells=[r for r in cases if r['image'] in imset]
                for metric in ['ssimulacra2','ssimulacra2_jpxl']:
                    diffs=[r['metrics'][metric]-int(r['key'].split('-')[-1]) for r in cells]
                    gates[label+'-'+metric]=dict(n=len(diffs),below=sum(x<0 for x in diffs),worst=min(diffs,default=None))
        else:
            gates['over']=sum(r['over'] for r in cases)
            fraction=.03 if mode=='b-fast' else .02
            gates['under']=sum(r['cap']-r['size']>max(8,int(r['cap']*fraction)) for r in cases)
        result[mode]=gates
        for e in [3,5,7,9]:
            key=f'{mode}-vs-{e}'
            per_image={}
            rates={}
            def pts(c):
                return [(r['size'],r['metrics']['ssimulacra2']) for r in c]
            for n in candidates:
                a,b=rows_for(n,mode),rows_for(n,'c-'+str(e))
                v,span=bd(pts(a),pts(b))
                if v is not None:
                    rates[n]=v
                row=dict(bd=v,span_or_exclusion=span)
                # Single-pass diagnostic only. Never presented as interleaved throughput.
                matched=[]
                for t in a:
                    if not b:
                        continue
                    ref=min(b,key=lambda x:(abs(x['ns']/t['ns']-1),x['size'],x['key']))
                    if abs(ref['ns']/t['ns']-1)<=.05:
                        matched.append([t['metrics']['ssimulacra2']-ref['metrics']['ssimulacra2'],t['size']/ref['size']])
                row['equal_time_diagnostic']=np.median(matched,axis=0).tolist() if matched else None
                per_image[n]=row
            details[key]=per_image
            table=by_group(info,rates)
            table['eligible']=len({info[n]['family'] for n in candidates})
            table['legacy']=distribution({n:rates[n] for n in (A9 if mode.startswith('b') else B8) if n in rates})
            result[key]=table
    write('lossy-results',result)
    write('lossy-images',details)

def timing(info,source='times',output='timing-results'):
    rows=read(source+'.jsonl')
    rss=read('memory.jsonl')
    results={}
    for name,key in PANEL.items():
        cells=[r for r in rows if r.get('image')==name]
        summary=[r for r in cells if r['phase']=='summary']
        if not summary:
            continue
        result=summary[-1]
        results[name]=result
        if 'error' in result:
            continue
        for k in (key,result['ref']):
            cal=next(r for r in cells if r['phase']=='calibrate' and r['key']==k)
            data=[r for r in cells if r['phase']=='timed' and r['key']==k]
            s=diag_stats(data)
            # wait4 on the child of the Python driver can include its pre-exec
            # high-water mark. Only publish isolated measurements from GNU time.
            s.pop('rss_mib')
            samples=[r['peak_kib'] for r in rss if r['image']==name and r['key']==k
                     and r['source']==source+'.jsonl' and r['stream']==cal['stream']
                     and r['available']>=8*2**30 and not r['swap']]
            s['rss_mib']=stats.median(samples)/1024 if len(samples)==12 else None
            s['rss_samples']=len(samples)
            s.update(size=cal['size'],score=cal.get('metrics',{}).get('ssimulacra2'),
                     mps=info[name]['width']*info[name]['height']/1000/s['median_ms'])
            s['control']=diag_stats([r for r in cells if r['phase']=='control' and r['key']==k])
            result[k]=s
    write(output,results)

def replay(primary):
    report=[]
    for r in read('times.jsonl'):
        if r['phase']!='calibrate' or (r['image'],r['key']) not in primary:
            continue
        base=primary[r['image'],r['key']]
        gap=abs(r['metrics']['ssimulacra2']-base['metrics']['ssimulacra2']) if 'metrics' in base else 0
        report.append(dict(image=r['image'],key=r['key'],identity=r.get('stream')==base['stream'],
                           score_delta=gap))
    write('replay',report)

def diagnostics(info,lossy_data,lossless_data):
    traces=read('trace.jsonl')
    base={**lossy_data,**lossless_data,**{(r['image'],r['key']):r
          for r in read('supplement.jsonl') if r['ok']}}
    rows=[]
    mismatch=[]
    for r in traces:
        n,k=r['image'],r['key']
        # Some additional Modular profile controls are outside the grid.
        before=base.get((n,k))
        if before and r.get('stream')!=before.get('stream'):
            mismatch.append([n,k])
        if n in A9 and k.startswith('b-balanced-') and r['ok']:
            fields=dict(re.findall(r'(\w+)=(\S+)',r['log'].split('trace:')[0]))
            rows.append(dict(image=n,key=k,cap=r['cap'],size=r['size'],underfill=1-r['size']/r['cap'],
                             status=fields.get('status'),rescues=int(fields['fresh_rescues']),
                             prices=int(fields['full_prices']),grid_s=before['ns']/1e9 if before else None))
    write('diagnostics',dict(checked=sum((r['image'],r['key']) in base for r in traces),
                             mismatches=mismatch,balanced=rows))

if __name__=='__main__':
    check()
    archived()
    info={r['name']:r for r in rows()}
    raw={kind:audit(kind,info) for kind in ('lossy','lossless')}
    lossy(info,raw['lossy'])
    lossless(info,raw['lossless'])
    supplemental_classes(info,raw['lossless'])
    timing(info)
    timing(info,'extended','extended-results')
    replay({**raw['lossy'],**raw['lossless']})
    diagnostics(info,raw['lossy'],raw['lossless'])
