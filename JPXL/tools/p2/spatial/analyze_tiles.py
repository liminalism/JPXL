"""Paired, family-weighted diagnostics on a fixed six-target panel."""
from collections import defaultdict
import math
from statistics import mean,median
import numpy as np

from spatial import Path, ARMS, ALL, configure, joined, key, records, write
from summarize import bd

INTS = ('q width height original winner oracle ceiling start probes builds prices plans size '
        'm k step actual safe limited selected total select_us level_us quant_us second_us collect_us')
FLOATS = 's0 s1 beta first_score internal independent djxl_internal self_score'


def typed(r):
    for k in INTS.split():
        if r[k]!='':
            r[k]=int(r[k])
    for k in FLOATS.split():
        if r[k]!='':
            r[k]=float(r[k])
            assert math.isfinite(r[k])
    return r


def groups(rows):
    assert len(rows)%4==0
    for i in range(0,len(rows),4):
        g={r['arm']:typed(r) for r in rows[i:i+4]}
        assert list(g)==list(ALL) and len({key(v) for v in g.values()})==1
        yield g


def data():
    result=list(groups(records('sweep.csv')))
    assert len(result)==756
    for (item,prior),g in zip(joined(),result,strict=True):
        src,m,e,q=item
        a,z,b,c=g.values()
        assert key(a)==(src['image'],e,q) and a['family']==m['family']
        assert a['sha']==prior['prod'] and z['sha']==prior['fixed']
        assert a['first_score']==z['first_score'] and b['s0']==c['s0']
        assert z['winner']==prior['winner'] and z['original']==prior['original']
        for v in g.values():
            assert v['independent']!='' and v['self_decode'] and v['djxl']
    return result


def detail(g,arm):
    a,z,v=g['production'],g['zero'],g[arm]
    q=v['q']
    meets=v['internal']>=q
    keeps=meets and v['size']<=min(a['size'],z['size']) and (
        v['independent']>=max(a['independent'],z['independent']))
    strict=keeps and v['independent']>=q
    return dict(image=v['image'],family=v['family'],effort=v['effort'],q=q,arm=arm,
                area=v['width']*v['height'], k=v['k'], moved=int(v['original']!=v['start']),
                s0=v['s0'],actual0=a['first_score'],bias=v['s0']-a['first_score'] if v['k'] else '',
                seed_oct=math.log2(v['original']/v['winner']),
                error_oct=math.log2(v['start']/v['winner']),
                baseline=a['probes'],probes=v['probes'],oracle=v['oracle'],
                oracle_strict=int(v['oracle']==1 and v['ceiling']==1),
                ratio=v['size']/a['size'],size=v['size'],size0=a['size'],
                score=v['independent'],score0=a['independent'],floor=int(meets),
                same=int(a['sha']==v['sha']),preserves=int(keeps),strict=int(strict),
                select_us=v['select_us'],level_us=v['level_us'],quant_us=v['quant_us'],
                second_us=v['second_us'],collect_us=v['collect_us'],
                fraction=v['selected']/v['total'] if v['total'] else '',
                pair=int(v['total']>0), fallback=int(v['total']>0 and v['beta']==0.9),
                limited=v['limited'])


def details(data):
    rows=[detail(g,k) for g in data for k in ARMS[1:]]
    for r in rows:
        # Diagnostic only. Every input from the evaluated family is excluded.
        others=[s['bias'] for s in rows if s['family']!=r['family'] and s['bias']!=''
                and (s['effort'],s['q'],s['arm'])==(r['effort'],r['q'],r['arm'])]
        r['loo_residual']=r['bias']-median(others) if r['bias']!='' and others else ''
    return rows


def split(rows):
    for e in ('fast','balanced'):
        for arm in ARMS[1:]:
            p=[v for v in rows if v['effort']==e and v['arm']==arm]
            yield e,arm,'all',p
            for q in (50,65,75,85,90,95):
                yield e,arm,'Q'+str(q),[v for v in p if v['q']==q]
            for name,large in [('small',False),('large',True)]:
                s=[v for v in p if (v['area']>=512**2)==large]
                yield e,arm,name,s
                yield e,arm,name+'_Q85',[v for v in s if v['q']==85]


def pct(a,q=50):
    return float(np.percentile(a,q)) if a else ''


def accuracy(e,arm,tag,p):
    def total(test):
        return sum(test(r) for r in p)
    errors=[abs(r['error_oct']) for r in p]
    levels=[abs(r['bias']) for r in p if r['bias']!='']
    return dict(effort=e,arm=arm,panel=tag,n=len(p),sampled=len(levels),
        abs_med=pct(levels),mae=mean(levels) if levels else '',abs90=pct(levels,90),
        bias=pct([r['bias'] for r in p if r['bias']!='']),
        loo_med=pct([abs(r['loo_residual']) for r in p if r['loo_residual']!='']),
        seed_med=pct([abs(r['seed_oct']) for r in p]),
        oct_med=pct(errors),oct90=pct(errors,90),moved=total(lambda r:r['moved']),
        baseline_one=total(lambda r:r['baseline']==1),one=total(lambda r:r['probes']==1),
        ceiling=total(lambda r:r['oracle']==1),
        gain=total(lambda r:r['baseline']>1 and r['probes']==1),
        lost=total(lambda r:r['baseline']==1 and r['probes']>1),
        baseline_probes=total(lambda r:r['baseline']),probes=total(lambda r:r['probes']),
        strict_one=total(lambda r:r['strict'] and r['probes']==1),
        ceiling_strict=total(lambda r:r['oracle_strict']),
        second=total(lambda r:r['pair']),bad_slope=total(lambda r:r['fallback']),
        limited=total(lambda r:r['limited']))


def collect(e,arm,tag,p):
    for mode in ('all','moved','retained'):
        s=[r for r in p if mode=='all' or r['moved']==(mode=='moved')]
        if not s:
            continue
        times=[v['collect_us'] for v in s]
        yield dict(effort=e,arm=arm,panel=tag,starts=mode,n=len(s),
            tiles_us=pct([r['select_us'] for r in s]),level_us=pct([r['level_us'] for r in s]),
            step_quant_us=pct([r['quant_us'] for r in s if r['pair']]),
            step_score_us=pct([r['second_us'] for r in s if r['pair']]),
            blocks_share=pct([r['fraction'] for r in s if r['pair']]),
            median_us=pct(times),p90_us=pct(times,90),
            under1500=sum(us<=1500 for us in times))


def quality(e,arm,tag,p):
    fam=defaultdict(list)
    for r in p:
        fam[r['family']].append(r['ratio'])
    return dict(effort=e,arm=arm,panel=tag,n=len(p),
        ratio=median(median(v) for v in fam.values()),
        raw_median=median(v['ratio'] for v in p),
        total_delta=sum(r['size']-r['size0'] for r in p),
        identical=sum(r['same'] for r in p),bigger=sum(r['ratio']>1 for r in p),
        worse=sum(r['score']<r['score0'] for r in p),
        no_regression=sum(r['preserves'] for r in p),
        strict=sum(r['strict'] for r in p),floor=sum(r['floor'] for r in p),
        control_misses=sum(r['score0']<r['q'] for r in p),
        misses=sum(r['score']<r['q'] for r in p),
        introduced=sum(r['score']<r['q']<=r['score0'] for r in p),
        repaired=sum(r['score0']<r['q']<=r['score'] for r in p),
        worst0=max(0,max(r['q']-r['score0'] for r in p)),
        worst=max(0,max(r['q']-r['score'] for r in p)))


def curves(e,arm,p):
    for family in sorted({r['family'] for r in p}):
        cells=[v for v in p if v['family']==family]
        assert len(cells)==6 and len({v['image'] for v in cells})==1
        value,span=bd([(r['size'],r['score']) for r in cells],
                      [(r['size0'],r['score0']) for r in cells])
        yield dict(effort=e,arm=arm,family=family,image=cells[0]['image'],
                   area=cells[0]['area'],bd_pct=value if value is not None else '',
                   lo=span[0] if value is not None else '',hi=span[1] if value is not None else '',
                   skipped=span if value is None else '')


def tables(inputs):
    rows=details(inputs)
    parts=list(split(rows))
    yield 'diagnostics',rows
    yield 'accuracy',[accuracy(*p) for p in parts]
    yield 'collection',[r for p in parts for r in collect(*p)]
    yield 'quality',[quality(*p) for p in parts]
    curve_rows=[]
    rates=[]
    for e,arm,tag,p in parts:
        if tag!='all':
            continue
        part=list(curves(e,arm,p))
        curve_rows.extend(part)
        for subset in ('all','small','large'):
            used=[r for r in part if subset=='all' or (r['area']>=512**2)==(subset=='large')]
            values=[v['bd_pct'] for v in used if v['bd_pct']!='']
            rates.append(dict(effort=e,arm=arm,panel=subset,n=len(used),usable=len(values),
                              median_pct=pct(values),p90_pct=pct(values,90),
                              larger=sum(v>0 for v in values)))
    yield 'curves',curve_rows
    yield 'bd_rate',rates


if __name__=='__main__':
    configure()
    for name,rows in tables(data()):
        write(Path(name+'.csv'),rows)
        print(name,len(rows),flush=True)
