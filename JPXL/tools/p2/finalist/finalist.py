"""Frozen fitting requests, controls and actual fixed-cover winner replay."""
import csv
import json
import math
import os
from pathlib import Path
import tempfile

import fitting
from fitting import run, split
from sweep import verify_stream

ARMS = ('production', 'zero', 'oracle_zero', 'oracle_unclamped')
TARGETS = (50, 65, 75, 85, 90, 95)
EFFORTS = ('fast', 'balanced')


def panel():
    items = []
    for e in EFFORTS:
        records = split(e)
        screen = {m['family'] for _,m,s in records if s}
        assert len(screen) == 22
        for r,m,excluded in records:
            if excluded:
                continue
            q = int(r['trace']['requested_score'])
            assert m['split'] == 'development' and m['family'] not in screen
            assert r['key'] == f'q-{e}-{q}' and q in TARGETS
            items.append((r, m, e, q))
    assert len({m['family'] for _,m,_,_ in items}) == 63
    assert len(items) == len({(m['family'],e,q) for _,m,e,q in items}) == 756
    return sorted(items, key=lambda x:(x[1]['width']*x[1]['height'], x[3]!=85, x[3], x[2]))


def encode(item, arm, winner, tmp, trace):
    r, m, _, _ = item
    src = Path(m['path'])
    assert run.sha(src) == m['sha256']
    stream, log = tmp/'candidate.jxl', tmp/'trace.jsonl'
    stream.unlink(missing_ok=True)
    log.unlink(missing_ok=True)
    cmd = run.cmd(src, stream, r['key'], 4)
    cmd[0] = './optimized' if arm == 'production' else './neighbors'
    env = dict(os.environ)
    assert arm in ARMS and (arm in ARMS[2:]) == (winner is not None)
    if arm != 'production':
        env['P2_OFFSET'] = {'zero':'zero','oracle_zero':f'exact={winner}',
                            'oracle_unclamped':f'wide={winner}'}[arm]
    if trace:
        env.update(JPXL_RATE_TRACE='1', JPXL_QUALITY_TRACE=str(log))
    health = run.health()
    assert not health['swap'] and health['available'] >= 8*2**30
    result = run.invoke(cmd, 4, env)
    assert result['rc'] == 0, (arm, r['image'], r['key'], result['log'][-640:])
    result.update(stream=run.sha(stream), size=stream.stat().st_size, out=stream)
    if trace:
        result['trace'] = json.loads(log.read_text())
    return result


def traced(item, arm, out):
    r, m, e, q = item
    trace = out['trace']
    probes = [p for p in trace['probes'] if p['kind']=='pixel']
    assert len(probes) == trace['pixel_probes'] and probes
    assert not trace['surrogate_probes'] and not trace['policy_trials']
    assert trace['requested_score']==q and trace['score_guard']==0
    assert not trace.get('routed_candidates') and trace['final_exact_bytes']==out['size']
    assert trace['predicted_rung']==r['trace']['predicted_rung']
    p = probes[0]
    row = dict(image=r['image'], family=m['family'], effort=e, q=q, arm=arm,
               area=m['width']*m['height'], predicted=trace['predicted_rung'], first=p['rung'],
               scale=p['effective_scale'], first_score=p['score'], probes=len(probes),
               builds=trace['structural_builds'], prices=trace['exact_prices'],
               status=trace['status'], internal=trace['achieved_score'], size=out['size'],
               sha=out['stream'], winner='', final_scale='', band='', full_band='',
               anchor='', plans='', low_scale='', high_scale='', low_score='', high_score='')
    if arm == 'production':
        assert row['sha']==r['stream'] and row['first']==row['predicted']
        return row
    def fields(prefix):
        return [s.split()[1:] for s in out['log'].splitlines() if s.startswith(prefix+' ')]
    (winning,) = fields('winner12')
    chosen, scale, band, full = winning
    plans = fields('structure11')
    local = fields('local12')
    assert len(local) == (2 if arm=='zero' else 0)
    row.update(winner=int(chosen), final_scale=int(scale), band=float(band),
               full_band=float(full), anchor='/'.join(plans[0][1:]), plans=len(plans))
    assert row['builds']==1 and row['anchor']
    assert [v[0] for v in plans] == ['fresh']+['both']*(len(plans)-1)
    assert len({tuple(v[1:]) for v in plans})==1
    assert len(plans) >= len(probes)+len(local)+int(row['first']!=row['predicted'])
    assert p['structure']==('fresh' if row['first']==row['predicted'] else 'reuse')
    assert all(v['structure']=='reuse' for v in probes[1:])
    assert any(v['rung']==row['winner'] and v['effective_scale']==row['final_scale']
               and v['score']==row['internal'] for v in probes)
    for label, (_,s,value) in zip(('low','high'), local):
        row[label+'_scale'], row[label+'_score'] = int(s), float(value)
    return row


def configure():
    fitting.PRODUCTION = 'c73d8d3a2663fdef3bc32c4babd7f1c69138f00821a4c1366b001cb85457e9f5'
    fitting.PILOT = 'd5e5366a75b6fe924032784aee20d514df6e6f8c8e03a895ed6d5d38a16ea6dc'
    fitting.configure()


def check(group):
    prod, z, exact, wide = [group[k] for k in ARMS]
    for key in ('first','first_score','scale'):
        assert z[key] == prod[key], (key, z[key], prod[key])
    assert z['band']==exact['band']==min(2.5,z['full_band'])
    assert wide['band']==wide['full_band']==z['full_band']
    assert z['low_scale'] <= z['final_scale'] <= z['high_scale']
    for v in (exact, wide):
        assert v['anchor']==z['anchor'] and v['first']==z['winner']
        assert v['first_score']==z['internal'] and v['scale']==z['final_scale']
    if z['band']==wide['band']:
        assert exact['sha']==wide['sha'] and exact['probes']==wide['probes']


def request(item, tmp):
    group, cache = {}, {}
    for arm in ARMS:
        winner = group['zero']['winner'] if arm in ARMS[2:] else None
        out = encode(item,arm,winner,tmp,True)
        row = traced(item,arm,out)
        if out['stream'] not in cache:
            cache[out['stream']] = verify_stream(out, item[1], tmp)
        group[arm] = dict(**row, **cache[out['stream']])
    check(group)
    return list(group.values())


def write(path, rows):
    rows = list(rows)
    tmp = path.with_suffix('.partial')
    with tmp.open('w', newline='') as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def records(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


if __name__ == '__main__':
    configure()
    root = Path('cells12')
    root.mkdir(exist_ok=True)
    all_rows = []
    with tempfile.TemporaryDirectory(dir='.') as d:
        for i,item in enumerate(panel()):
            r,m,e,q = item
            path = root/f'{i:03d}.csv'
            if not path.exists():
                write(path, request(item,Path(d)))
                print(i+1, r['image'], e, q, flush=True)
            block = records(path)
            assert [v['arm'] for v in block]==list(ARMS)
            assert all((v['image'],v['effort'],int(v['q']))==(r['image'],e,q) for v in block)
            assert block[0]['sha']==r['stream'] and run.sha(Path(m['path']))==m['sha256']
            all_rows.extend(block)
    assert len(all_rows)==3024
    write(Path('replay.csv'),all_rows)
