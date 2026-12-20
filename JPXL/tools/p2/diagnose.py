"""Split reconstruction and scorer differences. Measure first-probe shadow cost."""
import csv
import numpy as np
import run
from analyze import save
from capture import records


def diagnose():
    run.check()
    meta = {r['name']: r for r in run.rows()}
    december = []
    shadow = []
    for effort in ['fast', 'balanced']:
        with open('base-'+effort+'.csv') as f:
            data = list(csv.DictReader(f))
        assert len(data) == 582
        for r in data:
            if r['image'] in run.B8:
                decoder_miss = float(r['djxl_internal']) < int(r['q'])
                cause = ('both' if decoder_miss else 'scorer') if int(r['below']) else 'met'
                december.append(dict(r, miss_stage=cause))
        families = sorted(set(r['family'] for r in data))
        for short in [False, True]:
            d = [r for r in data if (min(meta[r['image']]['width'], meta[r['image']]['height']) <= 112) == short]
            print(effort, 'short', short, len(d), sum(int(r['below']) for r in d),
                  max(float(r['deficit']) for r in d))
        for r in records('shadow-'+effort+'.jsonl'):
            family = meta[r['image']]['family']
            assert meta[r['image']]['split']=='development'
            p = r['trace']['probes'][0]
            if p['surrogate_score'] is None:
                continue
            shadow.append(dict(effort=effort, image=r['image'], family=family,
                               subset='screen' if family in families[::4] else 'fit',
                               q=int(r['key'].split('-')[-1]), canonical=p['score'],
                               proxy=p['surrogate_score'], proxy_ms=p['surrogate_millis'],
                               metric_ms=p['metric_ms'], render_ms=p['render_ms']))
        v = [r for r in shadow if r['effort']==effort and r['subset']=='screen']
        print(effort,len(v),'proxy, full, render, abs err',
              np.median([[r['proxy_ms'], r['metric_ms'], r['render_ms'],
                          abs(r['canonical']-r['proxy'])] for r in v],axis=0))
    assert len(december)==96
    save('december',december)
    save('shadow',shadow)


if __name__=='__main__':
    diagnose()
