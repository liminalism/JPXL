"""Time the rescue call on an isolated copy. Never use these builds for promotion timing."""
import json
from pathlib import Path
import re
import subprocess as sp
import tempfile

import run
from compare import CELLS, command, pin, read
from diagnose import table
from timing import tail


def build(root, variant):
    source = root / 'crates/jpxl-encode-policy/src'
    if variant == 'after':
        (source / 'entropy.rs').write_bytes(Path('token.rs').read_bytes())
    else:
        rate = source / 'rate.rs'
        start = 'prepared.stats.fresh_structure_rescues = 1;'
        end = 'finish_bounded_outcome(\n        prepared,\n        trace,\n        (chosen, plan, emission),'
        text = rate.read_text()
        assert text.count(start) == text.count(end) == 1
        rate.write_text(text.replace(start, 'let started = std::time::Instant::now();\n    ' + start)
                       .replace(end, 'eprintln!("rescue_ns={}", started.elapsed().as_nanos());\n    ' + end))
    sp.run(['cargo', 'build', '--locked', '--release', '-p', 'jpxl-cli'], cwd=root, check=True)
    sp.run(['strip', '--strip-debug', '-o', variant, root / 'target/release/jpxl'], check=True)
    pin(variant)


def measure():
    run.check()
    results = []
    rows = {r['name']: r for r in run.rows()}
    old = {(r['image'], r['key']): r for r in read('p0trace.jsonl')}
    with tempfile.TemporaryDirectory(dir='.') as td:
        tmp = Path(td)
        sp.run(['tar', 'xzf', 'src.tar.gz', '-C', tmp], check=True)
        for variant in ('before', 'after'):
            build(tmp / 'JPXL', variant)
        for i, k in CELLS:
            if not tail(i, k):
                continue
            assert run.sha(rows[i]['path']) == rows[i]['sha256']
            for variant in ('before', 'after'):
                args = command(variant, rows[i], k, tmp)
                args[-1].unlink(missing_ok=True)
                r = run.invoke(args, 4)
                assert r['rc'] == 0 and run.sha(args[-1]) == old[i, k]['stream'], r
                rescue = int(re.search(r'rescue_ns=(\d+)', r['log'])[1])
                results.append(dict(image=i, key=k, variant=variant, build=run.PINS[variant],
                                    rescue_ms=rescue/1e6, wall_ms=r['ns']/1e6))
                print(results[-1], flush=True)
    table('rescue', results)


if __name__ == '__main__':
    measure()
