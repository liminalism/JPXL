"""Analyze only observed fitting outcomes. No score or policy fitting."""
from collections import Counter
from statistics import median
from pathlib import Path
import math

from finalist import ARMS, TARGETS, EFFORTS, check, configure, panel, records, write


def number(v):
    for field in ('q','area','predicted','first','scale','probes','builds','prices',
                  'size','winner','final_scale','plans','low_scale','high_scale'):
        if v[field] != '':
            v[field] = int(v[field])
    for field in ('internal','first_score','band','full_band','independent','low_score',
                  'high_score','djxl_internal','butteraugli','p3'):
        if v[field] != '':
            v[field] = float(v[field])
            assert math.isfinite(v[field])
    return v


def groups(rows):
    assert len(rows)%4 == 0
    for i in range(0,len(rows),4):
        block = rows[i:i+4]
        assert [r['arm'] for r in block]==list(ARMS)
        assert len({(r['image'],r['q'],r['family'],r['effort']) for r in block})==1
        g = {r['arm']:number(r) for r in block}
        check(g)
        yield g


def read_all():
    data = list(groups(records('replay.csv')))
    items = panel()
    assert len(data)==len(items)
    for group,(r,m,e,q) in zip(data,items):
        a = group['production']
        assert (a['image'],a['family'],a['effort'],a['q'])==(r['image'],m['family'],e,q)
        assert a['sha']==r['stream']
        for v in group.values():
            assert v['djxl'] and v['self_decode']
    return data


def widths(z):
    q, band, full = z['q'], z['band'], z['full_band']
    scores = [z[k] for k in ('low_score','internal','high_score')]
    scales = [z[k] for k in ('low_scale','final_scale','high_scale')]
    rise = scores[2]-scores[0]
    span = math.log2(scales[2]/scales[0])
    slope = rise/span if span else 0
    inside = [0 <= s-q <= band for s in scores]
    sampled = sum(math.log2(scales[i+1]/scales[i]) for i in (0,1)
                  if inside[i] and inside[i+1])
    error = math.log(z['final_scale']/z['scale'])
    return dict(delta_ln=error, delta_oct=error/math.log(2),
                band=band, full_band=full, excess=scores[1]-q,
                points_per_oct=slope, monotone=int(scores[0]<scores[1]<scores[2]),
                width_oct=band/slope if slope>0 else '',
                wide_oct=full/slope if slope>0 else '',
                inside_low=int(inside[0]), inside_center=int(inside[1]),
                inside_high=int(inside[2]), sampled_oct=sampled)


def intact(v, *controls):
    return (v['internal'] >= v['q'] and v['size']<=min(c['size'] for c in controls)
            and v['independent']>=max(c['independent'] for c in controls))


def eligible(v,*controls):
    return v['independent']>=v['q'] and intact(v,*controls)


def identify(g):
    a,z,o,u = (g[k] for k in ARMS)
    drift = a['sha']!=z['sha']
    if z['probes']==1:
        cause = 'single'
    elif o['probes']==1:
        cause = 'A' if o['sha']==z['sha'] else 'other'
    elif u['probes']==1:
        cause = 'B' if u['sha']==z['sha'] else 'other'
    else:
        cause = 'C'
    exclusive = 'D' if drift and z['probes']>1 else cause
    row = dict(effort=z['effort'], q=z['q'], image=z['image'], family=z['family'],
               area=z['area'], predicted=z['first'], selected=z['winner'],
               zero_status=z['status'], drift=int(drift), cause=cause, bucket=exclusive,
               **widths(z))
    for v,tag in zip((a,z,o,u),('prod','zero','exact','wide')):
        row[tag+'_probes'] = v['probes']
        row[tag+'_sha_zero'] = int(v['sha']==z['sha'])
        row[tag+'_sha_prod'] = int(v['sha']==a['sha'])
        row[tag+'_bytes_delta'] = v['size']-a['size']
        row[tag+'_score_delta'] = v['independent']-a['independent']
        row[tag+'_below'] = int(v['independent']<v['q'])
        row[tag+'_intact'] = int(intact(v,a,z))
        row[tag+'_eligible'] = int(eligible(v,a,z))
    return row


def cohorts(data):
    for e in EFFORTS:
        part = [g for g in data if g['zero']['effort']==e]
        yield e, 'all', part
        for target in TARGETS:
            yield e, str(target), [g for g in part if g['zero']['q']==target]
        yield e, 'Q75_85_90', [g for g in part if g['zero']['q'] in (75,85,90)]
        yield e, 'small', [g for g in part if g['zero']['area']<512**2]
        yield e, 'larger', [g for g in part if g['zero']['area']>=512**2]


def summary(e, label, part, arm):
    rows = [g[arm] for g in part]
    pairs = [(g[arm],g['production'],g['zero']) for g in part]
    def count(pred):
        return sum(pred(v,a,z) for v,a,z in pairs)
    return dict(effort=e, panel=label, arm=arm, n=len(rows),
                one=sum(v['probes']==1 for v in rows), probes=sum(v['probes'] for v in rows),
                prices=sum(v['prices'] for v in rows), builds2=sum(v['builds']>1 for v in rows),
                equal_prod=count(lambda v,a,z:v['sha']==a['sha']),
                equal_zero=count(lambda v,a,z:v['sha']==z['sha']),
                one_equal_zero=count(lambda v,a,z:v['probes']==1 and v['sha']==z['sha']),
                one_equal_prod=count(lambda v,a,z:v['probes']==1 and v['sha']==a['sha']),
                bytes=sum(v['size'] for v in rows),
                delta_bytes=sum(v['size']-a['size'] for v,a,z in pairs),
                bigger=count(lambda v,a,z:v['size']>a['size']),
                worse=count(lambda v,a,z:v['independent']<a['independent']),
                internal_misses=sum(v['internal']<v['q'] for v in rows),
                independent_misses=sum(v['independent']<v['q'] for v in rows),
                max_deficit=max(0,max(v['q']-v['independent'] for v in rows)),
                new_miss=count(lambda v,a,z:v['independent']<v['q']<=a['independent']),
                repaired=count(lambda v,a,z:a['independent']<v['q']<=v['independent']),
                preserved_one=count(lambda v,a,z:v['probes']==1 and intact(v,a,z)),
                strict_one=count(lambda v,a,z:v['probes']==1 and eligible(v,a,z)),
                gained=count(lambda v,a,z:v['probes']==1 and a['probes']>1 and eligible(v,a,z)),
                lost=count(lambda v,a,z:v['probes']>1 and a['probes']==1),
                fewer=count(lambda v,a,z:v['probes']<min(a['probes'],z['probes'])
                            and eligible(v,a,z)))


def distribution(e, label, part):
    rows = [identify(g) for g in part]
    bucket = Counter(v['bucket'] for v in rows)
    cause = Counter(v['cause'] for v in rows)
    def med(values):
        x = list(values)
        return median(x) if x else ''
    return dict(effort=e, panel=label, n=len(rows), single=bucket['single'],
                A=bucket['A'], B=bucket['B'], C=bucket['C'], D=bucket['D'], other=bucket['other'],
                all_A=cause['A'], all_B=cause['B'], all_C=cause['C'],
                drift=sum(r['drift'] for r in rows),
                repeats_same_seed=sum(r['zero_probes']>1 and r['predicted']==r['selected']
                                      for r in rows),
                abs_ln=med(abs(r['delta_ln']) for r in rows),
                abs_oct=med(abs(r['delta_oct']) for r in rows),
                nonmonotone=sum(1-r['monotone'] for r in rows),
                undefined=sum(r['width_oct']=='' for r in rows),
                width_oct=med(r['width_oct'] for r in rows if r['width_oct']!=''),
                monotone_width=med(r['width_oct'] for r in rows if r['monotone']))


def analyze(data):
    rows = [identify(g) for g in data]
    write(Path('cases.csv'),rows)
    write(Path('effects.csv'),(summary(e,label,part,arm)
                              for e,label,part in cohorts(data) for arm in ARMS))
    write(Path('causes.csv'),(distribution(*c) for c in cohorts(data)))
    print('cases',len(rows), 'buckets',Counter(v['bucket'] for v in rows))


if __name__ == '__main__':
    configure()
    analyze(read_all())
