"""Reconcile quality traces, including full-resolution routed palette attempts."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import statistics
import sys

import run
from capture import records


def save(name, rows):
    with open(name+'.csv','w',newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def unpack(r, info):
    t = r.get('trace', {})
    image, key = r['image'], r['key']
    _,effort,q = key.split('-')
    q = int(q)
    line = next(x for x in r['log'].splitlines() if x.startswith('quality_target='))
    printed = dict(re.findall(r'(\w+)=(\S+)',line))
    routes = t.get('routed_candidates',[])
    route_count = sum(not x['exact'] for x in routes)
    count = int(printed['probes'])
    assert count == t.get('pixel_probes',0)
    # The CLI outcome is authoritative for routed winners. Use the full
    # precision trace scores instead of parsing its four-digit approximation.
    won = next((x for x in routes if x.get('bytes') == r['size'] and not x['pruned']
                and (r['size'] < t['final_exact_bytes'] or t['achieved_score'] < q)),None)
    shortcut = printed['status'] in ('fallback_lossless','routed_to_lossless') or bool(won and won['exact'])
    achieved = won['score'] if won else (100.0 if shortcut else t['achieved_score'])
    assert abs(float(printed['achieved'])-achieved)<.000051, (image,key,printed,won,achieved)
    m = r.get('metrics',{})
    internal, external = m.get('ssimulacra2_jpxl'), m.get('ssimulacra2')
    probes = [p for p in t.get('probes',[]) if p['kind']=='pixel']
    assert len(probes)==count
    return dict(image=image, family=info['family'], category=info['class'], split=info['split'],
                effort=effort, q=q, status=printed['status'], size=r['size'], hash=r['stream'],
                pixel=count, routed=route_count, full=count+route_count, shortcut=shortcut,
                one=int(not shortcut and count+route_count==1),
                first=probes[0]['score'] if probes else None, first_rung=t.get('predicted_rung'),
                rescue=int(t.get('structural_builds',0)>1), prices=int(printed['prices']),
                surrogate=t.get('surrogate_probes',0), internal=achieved, djxl_internal=internal,
                independent=external, recon_delta=internal-achieved if m else None,
                scorer_delta=external-internal if m else None,
                below=int(external<q) if m else None, deficit=max(0,q-external) if m else None,
                wall_ms=r['ns']/1e6, rss_kib=r['rss'])


def summary(rows):
    for effort in sorted(set(r['effort'] for r in rows)):
        group=[r for r in rows if r['effort']==effort]
        for label, sub in [('all',group),('95',[r for r in group if r['q']==95]),
                           ('dec',[r for r in group if r['image'] in run.B8])]:
            if not sub:
                continue
            n=len(sub)
            one=sum(r['one'] for r in sub)
            print(effort,label,n,'one',one,round(one/n,4),'mean',round(sum(r['full'] for r in sub)/n,4),
                  'pixel',sum(r['pixel'] for r in sub),'routed',sum(r['routed'] for r in sub),
                  'shortcut',sum(r['shortcut'] for r in sub),'rescue',sum(r['rescue'] for r in sub),
                  'below',sum(r['below'] or 0 for r in sub) if sub[0]['below'] is not None else '-',
                  'max',max(r['deficit'] or 0 for r in sub))
        assert all(r['internal']>=r['q'] for r in group)


def analyze(output, files):
    run.check()
    info={r['name']:r for r in run.rows()}
    rows=[unpack(r,info[r['image']]) for f in files for r in records(f+'.jsonl')]
    save(output,rows)
    summary(rows)
    if all(r['independent'] is not None for r in rows):
        groups=defaultdict(list)
        for r in rows:
            groups[r['effort'],r['category']].append(r)
        result=[]
        for (e,c),g in sorted(groups.items()):
            result.append(dict(effort=e,category=c,n=len(g),miss=sum(r['below'] for r in g),
                               median_recon=statistics.median(r['recon_delta'] for r in g),
                               median_scorer=statistics.median(r['scorer_delta'] for r in g),
                               min_scorer=min(r['scorer_delta'] for r in g),
                               max_deficit=max(r['deficit'] for r in g)))
        save(output+'-class',result)


if __name__=='__main__':
    analyze(sys.argv[1],sys.argv[2:])
