"""Per-request preservation and probe-count limits, without choosing by time."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from fitting import ARMS, OFFSETS, TARGETS, SMALL, configure, panel


def save(path, rows):
    rows = list(rows)
    if rows:
        with open(path + '.csv', 'w') as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def load_rows(path):
    data = defaultdict(dict)
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            for k in ('q', 'area', 'first', 'original', 'scale', 'size', 'structures',
                      'prices', 'probes'):
                r[k] = int(r[k])
            for k in ('initial_score', 'internal', 'independent'):
                r[k] = float(r[k])
            key = r['image'], r['q']
            assert r['arm'] not in data[key]
            data[key][r['arm']] = r
    return data


def validate(data):
    items = panel()
    assert len(data) == len(items) == 189
    for r, m, q in items:
        group = data[r['image'], q]
        assert tuple(group) == ARMS
        base, zero = group['production'], group['zero']
        fixed = [group[k] for k in ('zero', *OFFSETS)]
        assert base['sha'] == r['stream'] and base['first'] == zero['first']
        assert base['initial_score'] == zero['initial_score']
        assert len({v['first'] for v in fixed}) == 9
        assert {v['anchor'] for v in fixed} == {zero['anchor']} and zero['anchor']
        assert all(v['structures'] == 1 for v in fixed)
        for v in group.values():
            assert v['family'] == m['family'] and v['q'] == q
            assert v['self_decode'] and v['djxl']
        assert group['prev']['first'] == base['first']-1
        assert group['next']['first'] == base['first']+1
        for k in OFFSETS[2:]:
            assert abs(group[k]['scale']/base['scale'] - 2**(int(k)/16)) < .001


def feasible(v):
    return v['internal'] >= v['q'] and v['independent'] >= v['q']


def preserves(v, control):
    return (feasible(v) and v['size'] <= control['size']
            and v['independent'] >= control['independent'])


def eligible(group, arm):
    v = group[arm]
    return preserves(v, group['production']) and preserves(v, group['zero'])


def qualifies(group, arm):
    baseline = min(group[k]['probes'] for k in ('production', 'zero'))
    return eligible(group, arm) and group[arm]['probes'] < baseline


def choice(group):
    # Predeclare one timing candidate per request. Never choose a measured
    # minimum time from the sweep. Prefer fewer probes, then fewer bytes.
    arms = [k for k in OFFSETS if qualifies(group, k)]
    def key(k):
        v = group[k]
        return v['probes'], v['size'], -v['independent'], OFFSETS.index(k)
    return min(arms, key=key, default=None)


def opportunity(group):
    a, b = group['production'], group['zero']
    best = choice(group)
    z = group[best] if best else a
    same = [k for k in OFFSETS if eligible(group, k)]
    good = [k for k in OFFSETS if qualifies(group, k)]
    unpriced = [k for k in OFFSETS if group[k]['internal'] >= a['q']]
    keep = [k for k in ('zero', *OFFSETS) if preserves(group[k], a)]
    return dict(image=a['image'], family=a['family'], q=a['q'], area=a['area'],
                prod_probes=a['probes'], zero_probes=b['probes'], prod_bytes=a['size'],
                zero_bytes=b['size'], prod_score=a['independent'], zero_score=b['independent'],
                prod_frame=a['sha'], zero_frame=b['sha'], fixed_changed=int(b['sha'] != a['sha']),
                new_internal_hit=int(a['probes'] > 1 and any(group[k]['probes']==1 for k in unpriced)),
                new_prod_hit=int(a['probes'] > 1 and any(group[k]['probes']==1 for k in keep)),
                adjacent_hit=int(min(a['probes'], b['probes']) > 1 and
                                 any(group[k]['probes']==1 for k in good if k in ('prev', 'next'))),
                preserving=len(same), preserving_changed=sum(group[k]['sha'] != a['sha'] for k in same),
                fewer=len(good), best=best or '', probes=z['probes'], bytes_delta=z['size']-a['size'],
                score_delta=z['independent']-a['independent'], exact=int(z['sha']==a['sha']),
                new_hit=int(best is not None and z['probes'] == 1),
                initial=a['original'], selected=z['first'], final_sha=z['sha'])


def summary(name, groups, arm):
    req = list(groups)
    rows = [g[arm] for g in req]
    base = [g['production'] for g in req]
    return dict(panel=name, arm=arm, n=len(req), one=sum(r['probes']==1 for r in rows),
                probes=sum(r['probes'] for r in rows), built_again=sum(r['structures']>1 for r in rows),
                first_internal=sum(r['initial_score']>=r['q'] for r in rows),
                under_internal=sum(r['internal']<r['q'] for r in rows),
                under_external=sum(r['independent']<r['q'] for r in rows),
                worst_deficit=max(0, max(r['q']-r['independent'] for r in rows)),
                equal_stream=sum(r['sha']==b['sha'] for r,b in zip(rows,base)),
                byte_delta=sum(r['size']-b['size'] for r,b in zip(rows,base)),
                larger=sum(r['size']>b['size'] for r,b in zip(rows,base)),
                quality_loss=sum(r['independent']<b['independent'] for r,b in zip(rows,base)),
                new_miss=sum(r['independent'] < r['q'] <= b['independent'] for r,b in zip(rows,base)),
                fixed_miss=sum(b['independent'] < r['q'] <= r['independent'] for r,b in zip(rows,base)),
                vs_prod=sum(preserves(g[arm], g['production']) for g in req),
                vs_both=sum(eligible(g,arm) for g in req),
                fewer=sum(qualifies(g,arm) for g in req),
                new_hit=sum(qualifies(g,arm) and g[arm]['probes']==1 for g in req))


def panels(data):
    yield 'all', list(data.values())
    for large in (False, True):
        label = 'large' if large else 'small'
        cohort = [g for g in data.values() if (g['zero']['area'] >= SMALL)==large]
        yield label, cohort
        for q in TARGETS:
            yield f'{label}_Q{q}', [g for g in cohort if g['zero']['q'] == q]
    for q in TARGETS:
        yield f'Q{q}', [g for g in data.values() if g['zero']['q'] == q]


def headroom(name, groups):
    rows = [opportunity(g) for g in groups]
    def total(k):
        return sum(r[k] for r in rows)
    return dict(panel=name, n=len(rows), zero_changes=total('fixed_changed'),
                prod_one=sum(r['prod_probes']==1 for r in rows),
                zero_one=sum(r['zero_probes']==1 for r in rows),
                internal_lift=total('new_internal_hit'), prod_lift=total('new_prod_hit'),
                adjacent_lift=total('adjacent_hit'), joint_lift=total('new_hit'),
                pairs=total('preserving'), changed_pairs=total('preserving_changed'),
                fewer_pairs=total('fewer'), fewer_requests=sum(bool(r['best']) for r in rows),
                fewer_same=sum(r['exact'] for r in rows if r['best']),
                full_before=total('prod_probes'), full_after=total('probes'))


if __name__ == '__main__':
    configure()
    data = load_rows('sweep.csv')
    validate(data)
    opportunities = [opportunity(g) for g in data.values()]
    save('opportunities', opportunities)
    save('arms', (summary(label, g, arm) for label, g in panels(data) for arm in ARMS))
    save('headroom', (headroom(label, g) for label, g in panels(data)))
    print('unique streams',len({r['sha'] for g in data.values() for r in g.values()}))
    print('selected',Counter(r['best'] for r in opportunities))
    print(headroom('all', list(data.values())))
