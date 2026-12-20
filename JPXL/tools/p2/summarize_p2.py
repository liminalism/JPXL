"""Publish the family-disjoint P2 sensitivity study, one host per effort."""
import statistics as st
import sys

import run
from capture import records
from analyze import save, unpack
from summarize import bd


def analyze(effort):
    run.check()
    meta = {r['name']:r for r in run.rows()}
    def load(name):
        raw = list(records(name+'.jsonl'))
        assert all(r['ok'] for r in raw)
        rows = {(r['image'],r['key']):unpack(r,meta[r['image']]) for r in raw}
        assert len(rows)==len(raw) and all(r['split']=='development' and
               r['effort']==effort and r['internal']>=r['q'] for r in rows.values())
        return rows

    original = load(effort)
    families = sorted(set(r['family'] for r in original.values()))
    base = {k:r for k,r in original.items() if r['family'] in families[::4]}
    assert len(base)==150 and len(families)==96
    lift = load('scored-'+effort)
    window = load('window-'+effort)
    narrow = load('narrow-'+effort)
    accept = load('accept-'+effort)
    assert base.keys()==accept.keys()==window.keys()==narrow.keys()==lift.keys()
    # A change to entropy training can change palette competition via its
    # byte cap. Only reuse independent scores with proven stream identity.
    summaries=[]
    curves=[]
    detail=[]
    for label,rows in [('p1',base),('accept',accept),('lift',lift),('window',window),('narrow',narrow)]:
        for k,row in rows.items():
            detail.append(dict(variant=label,**row))
        for q in [0,85,95]:
            group = {k:r for k,r in rows.items() if q==0 or q==r['q']}
            measured = all(r['independent'] is not None for r in group.values())
            rates=[]
            if q==0 and measured:
                for family in families[::4]:
                    group_rates=[]
                    for image in sorted({r['image'] for r in rows.values() if r['family']==family}):
                        keys=[k for k,r in rows.items() if r['image']==image]
                        assert len(keys)==6
                        def points(src):
                            return [(src[k]['size'],src[k]['independent']) for k in keys]
                        rate,domain=bd(points(rows),points(base))
                        curves.append(dict(variant=label,effort=effort,family=family,image=image,
                                           bd_rate_pct=rate,domain=str(domain)))
                        if rate is not None:
                            group_rates.append(rate)
                    if group_rates:
                        rates.append(st.median(group_rates))
            def values(key):
                return [r[key] for r in group.values()]
            def ratio(key):
                return st.median(r[key]/base[k][key] for k,r in group.items())
            summaries.append(dict(effort=effort,variant=label,q=q or 'all',n=len(group),
                one=sum(values('one')),mean_full=st.mean(values('full')),full=sum(values('full')),
                pixel=sum(values('pixel')),routed=sum(values('routed')),shortcuts=sum(values('shortcut')),
                rescues=sum(values('rescue')),prices=sum(values('prices')),wall_ms=sum(values('wall_ms')),
                median_wall_ratio=ratio('wall_ms'),rss_max_kib=max(values('rss_kib')),
                rss_median_kib=st.median(values('rss_kib')),median_bytes_ratio=ratio('size'),
                independent_miss=sum(values('below')) if measured else None,
                worst_deficit=max(values('deficit')) if measured else None,
                min_delta=min(r['independent']-base[k]['independent'] for k,r in group.items()) if measured else None,
                bd_families=len(rates),median_bd_pct=st.median(rates) if rates else None))
    for name,table in [('screen',summaries),('curves',curves),('detail',detail)]:
        save(name+'-'+effort,table)
    for row in summaries[::3]:
        print(effort,row['variant'],*[round(v,4) if isinstance(v,float) else v for v in
              [row['one'],row['mean_full'],row['rescues'],row['median_bytes_ratio'],
               row['independent_miss'],row['worst_deficit'],row['min_delta'],row['median_bd_pct']]])


if __name__=='__main__':
    analyze(sys.argv[1])
