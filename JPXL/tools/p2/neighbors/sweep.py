"""Record final outcomes and all fixed-cover fingerprints. Do not time this run."""
import csv
from pathlib import Path
import tempfile

from fitting import ARMS, OFFSETS, configure, encode, panel, run


def traced(case, arm, tmp):
    r, m, q = case
    out = encode(r, m, arm, tmp, trace=True)
    t = out['trace']
    assert t['requested_score'] == q and t['score_guard'] == 0
    assert not t.get('routed_candidates') and not t['policy_trials']
    assert not t['surrogate_probes']
    probes = [p for p in t['probes'] if p['kind'] == 'pixel']
    assert len(probes) == t['pixel_probes'] and probes
    first = probes[0]
    assert t['predicted_rung'] == r['trace']['predicted_rung']
    if arm == 'production':
        assert out['stream'] == r['stream'] and t['achieved_score'] >= q
        assert first['rung'] == t['predicted_rung']
        return out, first, [], ''
    plans = [s.split()[1:] for s in out['log'].splitlines() if s.startswith('structure11 ')]
    assert len(plans) >= len(probes) + int(arm in OFFSETS)
    assert t['structural_builds'] == 1
    assert [p[0] for p in plans] == ['fresh'] + ['both']*(len(plans)-1)
    assert len({tuple(p[1:]) for p in plans}) == 1
    assert first['structure'] == ('fresh' if arm == 'zero' else 'reuse')
    assert all(p['structure'] == 'reuse' for p in probes[1:])
    return out, first, plans, '/'.join(plans[0][1:])


def check_start(arm, first, center):
    rung = center['rung']
    if arm in ('zero', 'prev', 'next'):
        assert first['rung'] == rung + {'zero':0, 'prev':-1, 'next':1}[arm]
    else:
        expected = center['effective_scale'] * 2**(int(arm)/16)
        assert abs(first['effective_scale'] - expected) <= first['hf_mul']
        assert (first['rung'] > rung) == (int(arm) > 0)


def verify_stream(out, m, tmp):
    src = Path(m['path'])
    dec = tmp / ('decoded' + src.suffix)
    own = run.decode(out['out'], dec, True)
    external = run.decode(out['out'], dec, False)
    metrics = run.score(src, dec)
    return dict(self_decode=own, djxl=external, independent=metrics['ssimulacra2'],
                djxl_internal=metrics['ssimulacra2_jpxl'],
                butteraugli=metrics['butteraugli'], p3=metrics['butteraugli_pnorm3'])


def request(case, tmp):
    r, m, q = case
    cache, arms = {}, {}
    for arm in ARMS:
        out, first, plans, digest = traced(case, arm, tmp)
        t = out['trace']
        if arm == 'production':
            baseline = first
        else:
            check_start(arm, first, baseline)
            if arm == 'zero':
                anchor = digest
                assert first['score'] == baseline['score']
            assert digest == anchor
        sha = out['stream']
        if sha not in cache:
            cache[sha] = verify_stream(out, m, tmp)
        arms[arm] = dict(image=r['image'], family=m['family'], q=q,
                         area=m['width'] * m['height'], arm=arm, anchor=digest,
                         plans=len(plans) if plans else '', structures=t['structural_builds'],
                         original=t['predicted_rung'], first=first['rung'],
                         scale=first['effective_scale'], initial_score=first['score'],
                         probes=t['pixel_probes'], prices=t['exact_prices'],
                         status=t['status'], internal=t['achieved_score'],
                         size=out['size'], sha=sha, **cache[sha])
    assert len({a['first'] for key,a in arms.items() if key != 'production'}) == 9
    return list(arms.values())


if __name__ == '__main__':
    configure()
    root = Path('sweep11')
    root.mkdir(exist_ok=True)
    items = panel()
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        for i, case in enumerate(items):
            path = root / f'{i:03}.csv'
            r, m, q = case
            if path.exists():
                with path.open() as f:
                    rows = list(csv.DictReader(f))
                assert [d['arm'] for d in rows] == list(ARMS)
                assert rows[0]['sha'] == r['stream']
            else:
                print(i, r['image'], q, flush=True)
                rows = request(case, Path(tmp))
                partial = path.with_suffix('.partial')
                with partial.open('w') as f:
                    w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
                    w.writeheader()
                    w.writerows(rows)
                partial.replace(path)
    with open('sweep.csv', 'w') as dest:
        for i in range(len(items)):
            with (root / f'{i:03}.csv').open() as f:
                if i:
                    next(f)
                dest.writelines(f)
    print('sweep complete', len(items))
