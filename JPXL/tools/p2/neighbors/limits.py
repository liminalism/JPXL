"""Explain the missing one-probe wins from completed sweep rows alone."""
from collections import Counter

from fitting import OFFSETS, configure
from summarize_neighbors import eligible, feasible, load_rows, panels, save, validate


def classify(g):
    a, z = g['production'], g['zero']
    if min(a['probes'], z['probes']) == 1:
        return 'control_one'
    if any(eligible(g, k) and g[k]['probes'] == 1 for k in OFFSETS):
        return 'win'
    rows = sorted((g[k] for k in (*OFFSETS, 'zero')), key=lambda r: r['first'])
    internal = [v for v in rows if v['probes'] == 1 and v['internal'] >= v['q']]
    if not internal:
        hits = sum(v['initial_score'] >= v['q'] for v in rows)
        return 'all_below' if not hits else 'all_above_or_at' if hits == len(rows) else 'spans'
    accepted = [v for v in internal if feasible(v)]
    if not accepted:
        return 'below_external'
    size = {v['first'] for v in accepted if v['size'] <= min(a['size'], z['size'])}
    score = {v['first'] for v in accepted
             if v['independent'] >= max(a['independent'], z['independent'])}
    assert size.isdisjoint(score)
    if size and score:
        for x, y in zip(rows, rows[1:]):
            if x['first'] in size and y['first'] in score:
                return 'tradeoff_neighbors'
        return 'tradeoff_other'
    return 'only_size' if size else 'only_score' if score else 'neither'


def explain(label, groups):
    counts = Counter(classify(g) for g in groups)
    names = ('control_one', 'all_below', 'all_above_or_at', 'spans', 'below_external',
             'neither', 'only_size', 'only_score', 'tradeoff_neighbors', 'tradeoff_other', 'win')
    assert set(counts).issubset(names)
    return dict(panel=label, n=len(groups), **{k: counts[k] for k in names})


if __name__ == '__main__':
    configure()
    data = load_rows('sweep.csv')
    validate(data)
    save('limits', (explain(label, groups) for label, groups in panels(data)))
