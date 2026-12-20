"""Summarize actual pairs and price sensitivity without consulting a holdout."""
from collections import defaultdict
import csv
import json
from pathlib import Path

from cases import SMALL
from matched_functions import compare, save
from outcomes import fitting, records
import run
from screen_select import choice
from summary_replan import read

run.check()
scores = read('score9')
screen = [r for r in scores if int(r['screen'])]
december = [r for r in scores if int(r['december'])]
assert (len(scores), len(screen), len(december)) == (151, 138, 16)
assert all(r['base_sha'] == r['sha'] for r in december)
assert all(float(r['internal']) >= int(r['q']) for r in scores)
prices = read('price9')
assert len(prices) == 450
plan = sum(int(r['ns']) for r in prices) / 1e6
scoring = sum(int(r['render_ms']) + .5 for r in prices)
local = plan / (plan + scoring)
print('plan_ms, render_ms, share', plan, scoring, local)


def stats(group, rows):
    def total(field):
        return sum(int(r[field]) for r in rows)
    return dict(group=group, n=len(rows), observe=total('observe'), change=total('correct'),
                base_one=total('base_one'), one=total('one'),
                gained=sum(r['one'] > r['base_one'] for r in rows),
                lost=sum(r['one'] < r['base_one'] for r in rows),
                base_full=total('base_full'), full=total('full'),
                min_plans=total('full') + total('correct'),
                base_miss=sum(float(r['fresh']) < int(r['q']) for r in rows),
                miss=sum(float(r['score']) < int(r['q']) for r in rows),
                worst_deficit=max(0, max(int(r['q']) - float(r['score']) for r in rows)),
                worse=sum(float(r['score']) < float(r['fresh']) for r in rows),
                growth=sum(int(r['size']) > int(r['base_size']) for r in rows),
                change_bytes=total('size') - total('base_size'),
                growth_pct=100 * (total('size')/total('base_size') - 1))


small = [r for r in screen if int(r['area']) < SMALL]
groups = [stats('screen', screen), stats('small', small),
          stats('observed', [r for r in small if int(r['observe'])])]
for q in run.Q:
    groups.append(stats('small_' + str(q), [r for r in small if int(r['q']) == q]))
groups.append(stats('q95', [r for r in screen if r['q'] == '95']))
for effort in ('fast', 'balanced'):
    groups.append(stats('december_' + effort, [r for r in december if r['effort'] == effort]))
save('panels9.csv', groups)
print('observed moves, former pooled, price only',
      *(sum(int(r[k]) for r in screen) for k in ['correct','old_pooled','price_only']))

# Higher prices only remove corrections. Use the exact same-host base
# output for each veto. Do not impute the outcome of any unmeasured move.
summaries, curves = [], []
for label, price in [('requested', .128), ('local', local), ('old', 3376/7156)]:
    for r in screen:
        change = int(r['safe']) and float(r['confidence']) >= .75 and float(r['gain']) > price
        r[label] = int(change and int(r['area']) < SMALL)
        assert r[label] <= int(r['correct'])
        if label == 'requested':
            assert r[label] == int(r['correct'])
    result, images = compare(screen, label)
    result['price'] = price
    summaries.append(result)
    curves.extend(images)
save('quality9.csv', summaries)
save('curves9.csv', curves)
save('moves9.csv', [r for r in screen if int(r['correct'])])

# Compare predicted hit gain to realized probe savings in each supported
# direction. Reuse out-of-family fitting outcomes. No fit on the screen.
by_direction = defaultdict(list)
model = json.loads(Path('gate.json').read_text())['balanced']
cases = fitting('balanced')[0]
outcomes = records('old/outcomes-balanced.jsonl')
for (r, m), o in zip(cases, outcomes, strict=True):
    if m['width'] * m['height'] >= SMALL:
        continue
    q = int(r['trace']['requested_score'])
    data = dict(q=q, step=o['step'], sigma=o['predicted'])
    d = choice('balanced', model, m, data)
    if d['correct']:
        by_direction['fit', q, o['step'] > 0].append((
            r['trace']['pixel_probes'], o['trace']['pixel_probes'], d['after'] - d['before']))
for r in small:
    if int(r['correct']):
        by_direction['screen', int(r['q']), float(r['step']) > 0].append((
            int(r['base_full']), int(r['full']), float(r['gain'])))
groups = []
for (sample, q, finer), values in sorted(by_direction.items()):
    saved = sum(a - b for a, b, _ in values)
    groups.append(dict(sample=sample, q=q, direction='finer' if finer else 'coarser',
                       moves=len(values), saved=saved, estimated_gain=sum(x[2] for x in values),
                       gained=sum(b == 1 and a > 1 for a, b, _ in values),
                       lost=sum(a == 1 and b > 1 for a, b, _ in values)))
save('directions9.csv', groups)
