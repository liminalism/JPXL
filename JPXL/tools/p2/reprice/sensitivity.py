"""Replay every stricter price cutoff on already measured choices, without fitting."""
import run
from matched_functions import compare, save
from summary_replan import read

run.check()
screen = [r for r in read('score9') if int(r['screen'])]
assert len(screen) == 138
cutoffs = sorted({.128} | {float(r['gain']) for r in screen if int(r['correct'])})
rows = []
for cutoff in cutoffs:
    for r in screen:
        r['kept'] = int(int(r['correct']) and float(r['gain']) > cutoff)
    stats, _ = compare(screen, 'kept')
    retained = [r for r in screen if r['kept']]
    stats.update(cutoff=cutoff, per_image_loss=sum(
        float(r['score']) < float(r['fresh']) for r in retained))
    rows.append(stats)

assert rows[0]['changed'] == sum(int(r['correct']) for r in screen)
assert rows[-1]['changed'] == 0
save('sensitivity9.csv', rows)
for s in rows:
    print(round(s['cutoff'], 4), s['changed'], s['one'], s['full'],
          s['new_miss'], s['per_image_loss'],
          round(100*(s['aggregate_size_ratio']-1), 4), round(s['mean_bd'], 4))
