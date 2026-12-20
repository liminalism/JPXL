"""Describe paired development timings using families as the sampling unit."""
import csv
import sys

import numpy as np

import run
from analyze import save


def summarize(effort):
    run.check()
    meta = {r['name']:r for r in run.rows()}
    output = []
    for variant in ('lift','replan','reblur'):
        with open(f'{variant}-{effort}-paired.csv') as f:
            rows=list(csv.DictReader(f))
        images=sorted(set(r['image'] for r in rows))
        families=sorted(set(meta[i]['family'] for i in images))
        assert len(images)==25 and len(families)==24
        assert all(meta[i]['split']=='development' for i in images)
        def by_family(field):
            per_image={i:np.median([float(r[field]) for r in rows if r['image']==i]) for i in images}
            return np.array([np.median([v for i,v in per_image.items() if meta[i]['family']==fam])
                             for fam in families])
        ratios=by_family('ratio')
        samples=np.random.default_rng(42).choice(ratios,size=(10000,len(ratios)))
        lo,hi=np.percentile(np.median(samples,axis=1),[2.5,97.5])
        def p95(key):
            return np.percentile(by_family(key+'_ns'),95)/1e6
        output.append(dict(effort=effort,variant=variant,pairs=len(rows),median=np.median(ratios),
                           low=lo,high=hi,p95_ratio=np.percentile(ratios,95),
                           base_p95_ms=p95('base'),trial_p95_ms=p95('trial'),
                           max_rss_kib=max(int(r['trial_rss']) for r in rows)))
    save('timing-'+effort,output)


if __name__=='__main__':
    summarize(sys.argv[1])
