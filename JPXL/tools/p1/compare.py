"""Same-host P1 ablations and replay. Stage these scripts beside P0 run.py."""
import json
import os
import sys
import tempfile
from pathlib import Path

import run

TAIL = {'ui_patches': 2, 'edge_highcontrast_1024': 1.5}
CELLS = [(i, f'b-balanced-{b}') for i in run.A9 for b in run.BPP]


def read(path):
    with open(path) as f:
        yield from map(json.loads, f)


def pin(name):
    run.PINS[name] = run.sha(name)


def command(binary, row, key, tmp, threads=4, cap=None):
    cmd = run.cmd(Path(row['path']), tmp / 'out.jxl', key, threads)
    cmd[0] = './' + binary
    if cap is not None:
        cmd[6:8] = ['--target-bytes', str(cap)]
    return cmd


def capture(binary, row, key, tmp, rss=False, oxide=False):
    assert run.sha(row['path']) == row['sha256']
    cmd = command(binary, row, key, tmp)
    out = cmd[-1]
    out.unlink(missing_ok=True)
    if rss:
        assert run.sha(binary) == run.PINS[binary]
        cmd = ['./usr/bin/time', '-o', tmp / 'rss', '-f', '%M', *cmd]
    r = run.invoke(cmd, 4, dict(os.environ, JPXL_RATE_TRACE='1'))
    assert r['rc'] == 0, r
    r.update(image=row['name'], key=key, binary=binary, stream=run.sha(out),
             size=out.stat().st_size, cap=int(row['width'] * row['height'] * float(key.split('-')[-1]) / 8))
    if rss:
        r['rss'] = int((tmp / 'rss').read_text())
    assert r['size'] <= r['cap'], r
    dec = tmp / ('decoded' + Path(row['path']).suffix)
    r['self'] = run.decode(out, dec, True)
    r['oracle'] = run.decode(out, dec, False)
    r['metrics'] = run.score(row['path'], dec)
    if oxide:
        pixels = tmp / 'oxide.npy'
        pixels.unlink(missing_ok=True)
        check = run.invoke(['./jxl-oxide', 'decode', '-q', '--output-format', 'npy',
                            '-o', pixels, out], 4)
        assert check['rc'] == 0 and pixels.stat().st_size > 0, check
        r['oxide'] = True
    return r


def compare(name, trial):
    run.check()
    rows = {r['name']: r for r in run.rows()}
    baseline = {(r['image'], r['key']): r for r in read('p0trace.jsonl')}
    binaries = trial.split(',')
    for binary in binaries:
        pin(binary)
    pin('usr/bin/time')
    run.PINS['time'] = run.PINS.pop('usr/bin/time')
    Path(name + '.host').write_text(json.dumps(run.host()))
    with tempfile.TemporaryDirectory(dir='.') as td, open(name + '.jsonl', 'x') as log:
        for i, k in CELLS:
            old = baseline[i, k]
            if 'fresh_rescues=1' not in old['log']:
                continue
            assert rows[i]['split'] != 'holdout'
            for binary in binaries:
                r = capture(binary, rows[i], k, Path(td), rss=True)
                print(json.dumps(r), file=log, flush=True)
                if binary in ('jp', 'memo'):
                    assert r['stream'] == old['stream']
                    assert r['log'].splitlines()[1:] == old['log'].splitlines()[1:]


if __name__ == '__main__':
    compare(*sys.argv[1:])
