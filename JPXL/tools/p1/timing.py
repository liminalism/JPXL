"""P0 paired-block rule applied to two byte-identical encoders, never across hosts."""
import json
import os
import sys
import tempfile
from pathlib import Path

import run
from compare import CELLS, TAIL, command, pin, read
from paired import median_ci


def tail(i, key):
    return i in TAIL and float(key.split('-')[-1]) >= TAIL[i]


def primary(i, key):
    return tail(i, key) or i in ('nat_cafe', 'nat_bike', 'nat_seascape', 'diff_madonnina')


def measure(name, panel):
    run.check()
    pin('memo')
    Path(name + '.host').write_text(json.dumps(run.host()))
    rows = {r['name']: r for r in run.rows()}
    old = {(r['image'], r['key']): r for r in read('p0trace.jsonl')}
    prior = {}
    dest = Path(name + '.jsonl')
    if dest.exists():
        for r in read(dest):
            assert r['build'] == run.PINS[r['binary']]
            prior.setdefault((r['image'], r['key']), []).append(r)
    with tempfile.TemporaryDirectory(dir='.') as td, dest.open('a') as log:
        tmp = Path(td)
        for i, k in sorted(CELLS, key=lambda cell: not tail(*cell)):
            if primary(i, k) != (panel == 'primary'):
                continue
            row = rows[i]
            base = old[i, k]
            assert run.sha(row['path']) == row['sha256']

            def trial(binary, block=-1, pos=0, t=4, scalar=False, exact=False):
                h = run.health()
                assert h['available'] >= 8 * 2**30 and h['swap'] == 0
                cmd = command(binary, row, k, tmp, t, base['cap'] if exact else None)
                cmd[-1].unlink(missing_ok=True)
                env = dict(os.environ, JPXL_DISABLE_AVX2='1') if scalar else None
                r = run.invoke(cmd, t, env)
                assert not r['rc'] and run.sha(cmd[-1]) == base['stream'], (i, k, binary, r)
                del r['log']
                r.update(image=i, key=k, binary=binary, build=run.PINS[binary],
                         health=h, block=block, pos=pos, threads=t, scalar=scalar,
                         exact=exact, stream=base['stream'])
                print(json.dumps(r), file=log, flush=True)
                return r['ns']

            # Both settings first see a warm four-core cache. Each control must
            # match the original P0 hash decoded by both decoders and scored.
            prev = [r for r in prior.get((i, k), []) if r['block'] >= 0]
            assert len(prev) % 4 == 0
            if not prev:
                for binary in ('jp', 'memo'):
                    trial(binary, t=1)
                trial('memo', t=1, scalar=True, exact=True)
                trial('memo', scalar=True)
                trial('jp')
                trial('memo', exact=True)
            ratios = []
            for block in range(24):
                order = ('jp', 'memo', 'memo', 'jp')
                if block % 2:
                    order = order[::-1]
                for pos in (0, 2):
                    times = {}
                    for j in (pos, pos + 1):
                        binary = order[j]
                        if 4 * block + j < len(prev):
                            p = prev[4 * block + j]
                            assert (p['binary'], p['block'], p['pos']) == (binary, block, j)
                            times[binary] = p['ns']
                        else:
                            times[binary] = trial(binary, block, j)
                    ratios.append(times['memo'] / times['jp'])
                if len(ratios) in (12, 24, 48):
                    lo, mid, hi = median_ci(ratios)
                    print(i, k, len(ratios), lo, mid, hi, flush=True)
                    if (hi - lo) / 2 <= .05 * mid:
                        break


if __name__ == '__main__':
    measure(*sys.argv[1:])
