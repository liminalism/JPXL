"""Distinguish one-probe reach from preservation, grouped by request."""
from collections import Counter

from fitting import OFFSETS, configure
from summarize_neighbors import (choice, feasible, load_rows, panels,
                                 qualifies, save, validate)


def funnel(group):
    a, z = group['production'], group['zero']
    candidates = [group[k] for k in OFFSETS]
    one = [v for v in candidates if v['probes'] == 1 and v['internal'] >= v['q']]
    target = [v for v in one if feasible(v)]
    size = [v for v in target if v['size'] <= min(a['size'], z['size'])]
    quality = [v for v in target if v['independent'] >= max(a['independent'], z['independent'])]
    wins = [k for k in OFFSETS if qualifies(group, k) and group[k]['probes']==1]
    assert len(wins) == sum(v in quality for v in size)
    return dict(any_internal=int(bool(one)), external=int(bool(target)), size=int(bool(size)),
                score=int(bool(quality)), joint=int(bool(wins)),
                unique=int(len(wins)==1), adjacent=int(any(k in wins for k in OFFSETS[:2])),
                sixteenth=int(any(k in wins for k in OFFSETS[2:4])),
                eighth=int(any(k in wins for k in OFFSETS[4:6])),
                quarter=int(any(k in wins for k in OFFSETS[6:])))


def summary(name, groups):
    repeats = [g for g in groups if min(g['production']['probes'],g['zero']['probes']) > 1]
    steps = Counter()
    for group in repeats:
        steps.update(funnel(group))
    return dict(panel=name, cases=len(groups), repeated_both=len(repeats), **steps)


def moves(groups):
    for g in groups:
        a, z = g['production'], g['zero']
        for k in OFFSETS:
            if not qualifies(g, k):
                continue
            v = g[k]
            yield dict(image=v['image'], family=v['family'], q=v['q'], area=v['area'],
                       arm=k, chosen=int(choice(g)==k), prod=a['probes'], fixed=z['probes'],
                       probes=v['probes'], size=v['size'], independent=v['independent'],
                       bytes_vs_prod=v['size']-a['size'], score_vs_prod=v['independent']-a['independent'],
                       bytes_vs_zero=v['size']-z['size'], score_vs_zero=v['independent']-z['independent'])


if __name__ == '__main__':
    configure()
    data = load_rows('sweep.csv')
    validate(data)
    save('funnel', (summary(label, groups) for label, groups in panels(data)))
    save('qualifying', moves(data.values()))
