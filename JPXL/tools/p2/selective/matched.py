"""Use fresh P1 scores and the same Colab decoder for both sides of every pair."""
from collections import defaultdict
import csv
import json

import numpy as np

import run
from summarize import bd


def read(path):
    with open(path) as f:
        return {(r['effort'],r['image'],r['q']):r for r in csv.DictReader(f)}


def save(path, rows):
    with open(path,'w') as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def compare(panel, arm):
    def col(name):
        return np.array([float(r[name]) for r in panel])
    changed = col(arm)==1
    size = np.where(changed, col('size'), col('base_size'))
    quality = np.where(changed, col('score'), col('fresh'))
    one = np.where(changed, col('one'), col('base_one'))
    full = np.where(changed, col('full'), col('base_full'))
    families = defaultdict(list)
    curves = []
    for image in sorted(set(r['image'] for r in panel)):
        indices = [i for i,r in enumerate(panel) if r['image']==image]
        assert len(indices)==6
        def pts(x,y):
            return [(int(x[i]),y[i]) for i in indices]
        delta, support = bd(pts(size,quality), pts(col('base_size'),col('fresh')))
        assert delta is not None
        family = panel[indices[0]]['family']
        families[family].append(delta)
        curves.append(dict(effort=panel[0]['effort'],arm=arm,image=image,family=family,
                           bd_pct=delta, support=support))
    rates = [np.median(v) for v in families.values()]
    assert len(rates)==22
    q = col('q')
    diff = quality-col('fresh')
    worst = panel[np.argmin(diff)]
    summary = dict(effort=panel[0]['effort'],arm=arm,changed=sum(changed),
                   one=int(sum(one)), full=int(sum(full)),
                   base_miss=sum(col('fresh')<q),miss=sum(quality<q),
                   base_q95=sum((q==95)&(col('fresh')<q)), q95=sum((q==95)&(quality<q)),
                   base_deficit=max(q-col('fresh')), deficit=max(q-quality),
                   new_miss=sum((quality<q)&(col('fresh')>=q)),
                   fixed=sum((quality>=q)&(col('fresh')<q)),
                   worst_delta=min(diff),worst_image=worst['image'], worst_q=worst['q'],
                   median_size_ratio=np.median(size/col('base_size')),
                   aggregate_size_ratio=sum(size)/sum(col('base_size')),
                   max_size_ratio=max(size/col('base_size')),
                   bd_pct=np.median(rates), mean_bd=np.mean(rates), p95_bd=np.percentile(rates,95),
                   worst_bd=max(rates), growing=sum(x>0 for x in rates), shrinking=sum(x<0 for x in rates))
    return summary, curves


run.check()
ref = read('reference.csv')
screen = read('select.csv')
assert len(screen)==276 and set(screen)=={k for k,r in ref.items() if int(r['screen'])}
with open('december95.csv') as f:
    controls = list(csv.DictReader(f))
assert len(controls)==16
for r in controls:
    row = ref[r['effort'],r['image'],'95']
    assert row['sha']==r['sha']
    r['fresh'] = row['fresh']
    r['fresh_miss'] = int(float(row['fresh'])<95)
save('matched-december.csv',controls)

# Check if archived external changes occur on identical decoded bytes.
with open('lossy.jsonl') as f:
    for line in f:
        p = json.loads(line)
        if not p['key'].startswith('q-'):
            continue
        _, e, q = p['key'].split('-')
        r = ref.get((e,p['image'],q))
        if r is None:
            continue
        assert p['stream']==r['sha'] and p['metrics']['ssimulacra2']==float(r['prior'])
        r['same_decoded_hash'] = int(r['djxl_hash']==p['oracle'])
assert all('same_decoded_hash' in r for r in ref.values())
save('drift.csv',list(ref.values()))
print('same decoded, same score counts',sum(r['same_decoded_hash'] for r in ref.values()),
      sum(float(r['delta'])==0 for r in ref.values()),len(ref))
with open('support.csv') as f:
    support = {(r['effort'],int(r['large']),r['q'],r['direction']):r for r in csv.DictReader(f)}
models = json.load(open('gate.json'))
for k, r in screen.items():
    row = ref[k]
    assert float(row['prior'])==float(r['base_score'])
    r['fresh'] = row['fresh']
    r['local_support'] = 0
    if int(r['correct']):
        large = int(float(r['share'])==models[k[0]]['costs'][1]['share'])
        side = 'finer' if float(r['proposal'])>0 else 'coarser'
        r['local_support'] = int(support[k[0],large,k[2],side]['local_safe']=='True')
    else:
        assert row['sha']==r['sha']

# Publish same-host scores for each primary request. Preserve the original
# mixed-source files in the private archive only.
published = []
for r in screen.values():
    item = {k:v for k,v in r.items() if k!='fresh'}
    item['base_score'] = r['fresh']
    if not int(r['correct']):
        item['score'] = r['fresh']
    published.append(item)
save('paired-scores.csv',published)

summaries, curves = [], []
for e in ['fast','balanced']:
    panel = [r for r in screen.values() if r['effort']==e]
    print(e, 'December misses', sum(r['fresh_miss'] for r in controls if r['effort']==e))
    for arm in ('correct','local_support'):
        summary, group = compare(panel,arm)
        summaries.append(summary)
        curves.extend(group)
        print(*summary.values())
save('matched.csv',summaries)
save('matched-curves.csv',curves)
