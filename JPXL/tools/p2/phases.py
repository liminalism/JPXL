"""Estimate the share of traced Q85 time in post-first probes and prices."""
import statistics

import run
from analyze import save
from capture import records

run.check()
meta = {r['name']: r for r in run.rows()}
rows = []
for effort in ('fast', 'balanced'):
    for r in records(effort+'.jsonl'):
        assert meta[r['image']]['split']=='development'
        if not r['key'].endswith('-85'):
            continue
        t = r['trace']
        extra = {}
        for kind in ['pixel', 'exact']:
            attempts = [p for p in t['probes'] if p['kind']==kind]
            extra[kind] = sum(p['plan_ms']+p['millis'] for p in attempts[1:])
        wall = r['ns']/1e6
        rows.append(dict(effort=effort, image=r['image'],wall_ms=wall,
                         **t['wall_by_phase'],extra_pixel_ms=extra['pixel'],
                         extra_price_ms=extra['exact'],share=sum(extra.values())/wall))
    subset = [r for r in rows if r['effort']==effort]
    assert len(subset)==97
    print(effort,statistics.median(r['share'] for r in subset))
save('phase-share',rows)
