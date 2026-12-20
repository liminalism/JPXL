"""Score the frozen gate, its counterfactuals and each forecast on Colab."""
import json
from pathlib import Path

import numpy as np
from matched_functions import compare, save
import run
from summary_replan import read
from utility import RISK, TARGETS, elapsed


def number(row, name):
    return float(row[name])


def flatten(r, t):
    assert (t['image'], t['q']) == (r['image'], r['q'])
    moved = int(r['supported'])
    actual = dict(actual_bytes_pct=100*(int(r['size'])/int(r['base_size'])-1),
                  actual_score_delta=number(r, 'score')-number(r, 'fresh'),
                  actual_margin=number(r, 'score')-int(r['q']),
                  measured_collection_ms=elapsed(t, 'B', 'A'))
    if moved:
        actual['actual_saved_ms'] = elapsed(t, 'B', 'C')
        actual['direct_net_ms'] = elapsed(t, 'A', 'C')
    return dict(r, **actual)


def accuracy(label, rows, base_rate):
    def col(name):
        return np.array([number(r, name) for r in rows])
    miss = col('actual_margin') < 0
    risk = col('risk')
    value = col('actual_saved_ms') - col('measured_collection_ms')
    p = col('net_ms')
    def mae(a):
        return np.mean(np.abs(col(a) - col('actual_'+a)))
    affordable = col('bytes_pct') <= 0
    quality = affordable & (col('score_delta') >= 0)
    low_risk = quality & (risk <= RISK)
    take = low_risk & (p > 0)
    return dict(panel=label, n=len(rows), byte_mae_pct=mae('bytes_pct'),
                score_delta_mae=mae('score_delta'), net_mae_ms=np.mean(np.abs(p-value)),
                time_sign_matches=sum((p>0) == (value>0)),
                actual_misses=miss.sum(), expected_misses=risk.sum(),
                brier=np.mean((risk-miss)**2), constant_fit_brier=np.mean((base_rate-miss)**2),
                pass_bytes=sum(affordable), also_score=sum(quality),
                also_risk=sum(low_risk), also_net=sum(take),
                admitted_grew=sum(take & (col('actual_bytes_pct') > 0)),
                admitted_lost=sum(take & (col('actual_score_delta') < 0)),
                admitted_missed=sum(take & miss), admitted_slower=sum(take & (value <= 0)))


def totals(name, rows, field):
    def col(k):
        return np.array([float(r[k]) for r in rows])
    changes = col(field) == 1
    def choose(k, base):
        return np.where(changes, col(k), col(base))
    score = choose('score', 'fresh')
    size = choose('size', 'base_size')
    full = choose('full', 'base_full')
    one = choose('one', 'base_one')
    return dict(panel=name, policy=field, n=len(rows), moved=sum(changes),
                one=int(sum(one)), full=int(sum(full)), plans=int(sum(full)+sum(changes)),
                misses=sum(score < col('q')), deficit=max(0, max(col('q')-score)),
                below_internal=sum(choose('internal', 'base_internal') < col('q')),
                losses=sum(score < col('fresh')), delta_bytes=int(sum(size - col('base_size'))),
                pct=100*(sum(size)/sum(col('base_size')) - 1))


def outcomes(rows):
    summary, curves, totals_by_group = [], [], []
    for r in rows:
        r['production'] = 0
        assert r['active_sha'] == (r['sha'] if int(r['correct']) else r['base_sha'])
    screen = [r for r in rows if int(r['screen'])]
    dec = [r for r in rows if int(r['december'])]
    assert (len(rows), len(screen), len(dec)) == (151, 138, 16)
    groups = [('screen', screen), ('eligible', [r for r in screen if int(r['eligible'])]),
              ('q95', [r for r in screen if r['q']=='95'])]
    groups += [('dec_'+e, [r for r in dec if r['effort']==e]) for e in ('fast', 'balanced')]
    for arm in ('production', 'price', 'unbudgeted', 'correct'):
        result, images = compare(screen, arm)
        summary.append(result)
        curves.extend(images)
        totals_by_group.extend(totals(k, panel, arm) for k, panel in groups)
    save('quality.csv', summary)
    save('curves.csv', curves)
    save('counts.csv', totals_by_group)


def upper_bound(rows):
    # Hindsight opportunity only. Never feed observed outcomes to decisions.
    joint = [r for r in rows if r['actual_bytes_pct'] <= 0 and
             r['actual_score_delta'] >= 0 and r['actual_margin'] >= 0]
    faster = [r for r in joint if r['direct_net_ms'] > 0]
    hits = [r for r in joint if r['one'] == '1' and r['base_one'] == '0']
    print('joint, faster among joint, gained hits among joint', len(joint), len(faster), len(hits))
    print('joint outcomes', [(r['image'],r['q']) for r in joint])


if __name__ == '__main__':
    run.check()
    assert run.host()['host'] == json.loads(Path('training.host').read_text())['host']
    rows = read('screen')
    outcomes(rows)
    times = {(r['image'], r['q']): r for r in read('alternative_time')}
    eligible = [flatten(r, times[r['image'], r['q']]) for r in rows if int(r['eligible'])]
    moves = [r for r in eligible if int(r['supported'])]
    assert len(eligible) == len(times) == 54
    assert len(read('repeat')) == len(moves)*2
    save('forecasts.csv', moves)
    fits = [r for r in read('crossfit') if r['actual_margin']]
    base_rate = np.mean([float(r['actual_margin']) < 0 for r in fits])
    results = [accuracy('fit', fits, base_rate), accuracy('screen', moves, base_rate)]
    for q in TARGETS:
        panel = [r for r in moves if int(r['q']) == q]
        if panel:
            results.append(accuracy(str(q), panel, base_rate))
    save('accuracy.csv', results)
    upper_bound(moves)
    print('average collection', np.mean([r['measured_collection_ms'] for r in eligible]))
