"""Fixed Balanced fitting panel and common high-memory Colab checks."""
import json
import os
from pathlib import Path

import run
from train import split

PRODUCTION = '7d05fd479af0c9d2f9dba7334e34e569a9cd49c131c297497fab4bb49badecdf'
PILOT = '7402e62d4e36c9ae1648cc1f2f67f68e0ca97b881a1baac030262132f53d26b1'
OFFSETS = ('prev', 'next', '-1', '1', '-2', '2', '-4', '4')
ARMS = ('production', 'zero', *OFFSETS)
TARGETS = (75, 85, 90)
SMALL = 512**2


def configure():
    assert not any(k.startswith(('JPXL_', 'P2_')) for k in os.environ)
    run.PINS.update(optimized=PRODUCTION, neighbors=PILOT)
    run.check()
    host = Path('neighbors.host')
    info = run.host()
    if host.exists():
        frozen = json.loads(host.read_text())
        for field in ('host', 'cpu', 'binaries', 'topology', 'ram'):
            assert info[field] == frozen[field]
    else:
        host.write_text(json.dumps(info))


def panel():
    data = split('balanced')
    excluded = {m['family'] for _, m, screen in data if screen}
    items = []
    for r, m, screen in data:
        q = int(r['trace']['requested_score'])
        if screen or q not in TARGETS:
            continue
        assert m['split'] == 'development' and m['family'] not in excluded
        assert r['key'] == f'q-balanced-{q}'
        items.append((r, m, q))
    assert len(items) == 189 and len(excluded) == 22
    assert len({(m['family'], q) for _, m, q in items}) == 189
    assert len({m['family'] for _, m, _ in items}) == 63
    return sorted(items, key=lambda t: (t[1]['width']*t[1]['height'], t[2]!=85, t[2]))


def encode(r, m, arm, tmp, trace=False):
    assert arm in ARMS
    source = Path(m['path'])
    assert run.sha(source) == m['sha256']
    out = tmp / 'candidate.jxl'
    path = tmp / 'trace.jsonl'
    out.unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    command = run.cmd(source, out, r['key'], 4)
    env = dict(os.environ)
    command[0] = './optimized' if arm == 'production' else './neighbors'
    if arm != 'production':
        env['P2_OFFSET'] = arm
    if trace:
        env.update(JPXL_RATE_TRACE='1', JPXL_QUALITY_TRACE=str(path))
    status = run.health()
    assert not status['swap'] and status['available'] >= 8*2**30
    result = run.invoke(command, 4, env)
    assert result['rc'] == 0, (r['image'], r['key'], arm, result['log'][-900:])
    result.update(stream=run.sha(out), size=out.stat().st_size, out=out)
    if trace:
        result['trace'] = json.loads(path.read_text())
    return result
