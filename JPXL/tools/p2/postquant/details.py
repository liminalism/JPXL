"""Break out independent quality tails and the cost of discarded plans."""
import csv

import numpy as np
import run


def read(name):
    with open(name) as f:
        return list(csv.DictReader(f))


def summarize(effort, q, rows):
    assert len(rows) == (138 if q == 'all' else 23)

    def column(key):
        return np.array([float(r[key]) for r in rows])

    extra = column('step') != 0
    hit = column('one') == 1
    target = column('q')
    base = column('base_score')
    trial = column('score')
    # The shared harness logs the predicted first score in the sigma field.
    error = abs(column('sigma') - column('base_first'))
    return [
        effort, q, len(rows), sum(extra),
        max(0, max(target - base)), max(0, max(target - trial)),
        sum(trial - base < -1), *np.percentile(error, [50, 90]),
        np.median(abs(column('first') - target)),
        sum(extra & hit), sum(~extra & hit),
    ]


def p95(rows, prefix):
    samples = [int(r[prefix + t + '_ns']) for r in rows for t in 'ab']
    return np.percentile(samples, 95) / 1e6


run.check()
cases = read('post.csv')
timings = read('timing.csv')
with open('details.csv', 'w') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow(('effort q n extra base_deficit trial_deficit loss_gt_one '
                     'p50_pred_error p90_pred_error median_abs_after realigned retained').split())
    for effort in ('fast', 'balanced'):
        panel = [r for r in cases if r['effort'] == effort]
        for q in ('all', '50', '65', '75', '85', '90', '95'):
            rows = [r for r in panel if q == 'all' or r['q'] == q]
            result = summarize(effort, q, rows)
            if q in ('all', '95'):
                print(*result)
            writer.writerow(result)
        rows = [r for r in timings if r['effort'] == effort]
        assert len(rows) == 23
        print(effort, 'p95 ms P1 and trial', p95(rows, 'p1'), p95(rows, 'test_'))
