"""Post-run support diagnostic. No tuning, retraining, or model replacement."""
import csv
import json
from pathlib import Path

import run
from outcomes import fitting, records
from calibrate import arm
from screen_select import choice


def effects(rows):
    return dict(n=len(rows), lost=sum(r[0] == 1 and r[1] > 1 for r in rows),
                gained=sum(r[0] > 1 and r[1] == 1 for r in rows),
                saved=sum(a-b for a,b in rows))


def subset(e, large, pairs, screen, models):
    # Diagnostic only. The actually measured gate pools errors and outcome
    # evidence across both cost tiers. Count support within each tier.
    cohort = [(r,m,o) for r,m,o in pairs if (m['width']*m['height'] >= 512**2) == large]
    n = len(set(m['family'] for r,m,o in cohort))
    output = []
    for q in run.Q:
        for i, label in enumerate(('coarser','finer')):
            trials = [(r, o) for r,m,o in cohort if r['trace']['requested_score']==q]
            assert len(trials)==n
            support = arm(trials, bool(i))
            band = models[e]['bands'][str(q)]['sides'][i]
            if not band['safe']:
                continue
            fitting_moves = []
            for r,m,o in cohort:
                if r['trace']['requested_score']!=q or not o['step'] or (o['step']>0)!=bool(i):
                    continue
                fake = dict(q=q,step=o['step'],sigma=o['predicted'])
                d = choice(e,models[e],m,fake)
                if d['correct']:
                    fitting_moves.append((r['trace']['pixel_probes'],o['trace']['pixel_probes']))
            actual = [(int(v['base_full']), int(v['full'])) for v in screen
                      if int(v['q'])==q and v['effort']==e and int(v['correct'])
                      and (float(v['proposal']) > 0)==bool(i)
                      and float(v['share']) == models[e]['costs'][int(large)]['share']]
            a, b = effects(fitting_moves), effects(actual)
            output.append(dict(effort=e, large=int(large), q=q, direction=label,
                               families=n, pooled_trials=band['n'], local_trials=support['n'],
                               local_safe=support['safe'], fit_moves=a['n'], fit_saved=a['saved'],
                               moves=b['n'], lost=b['lost'], gained=b['gained'], saved=b['saved']))
    return output


run.check()
models = json.loads(Path('gate.json').read_text())
with open('select.csv') as f:
    screen = list(csv.DictReader(f))
rows = []
for e in ('fast','balanced'):
    cases, *_ = fitting(e)
    pairs = [(r,m,o) for (r,m),o in zip(cases,records('outcomes-'+e+'.jsonl'),strict=True)]
    for large in (False, True):
        group = subset(e, large, pairs, screen, models)
        rows.extend(group)
        print(e,large,[(r['q'],r['direction'],r['local_trials'],r['local_safe'],
                        r['fit_moves'],r['fit_saved'],r['moves'],r['saved']) for r in group])
assert sum(r['moves'] for r in rows)==sum(int(v['correct']) for v in screen)
with open('support.csv','w') as f:
    w = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
