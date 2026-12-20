"""Frozen acceptance. Any divergence from P0 invalidates exact reuse."""
import json
import os
import sys
import tempfile
from pathlib import Path

import run
from compare import capture, command, pin, read


def validate(expected):
    run.check()
    pin('memo')
    pin('jxl-oxide')
    assert run.PINS['memo'] == expected
    meta = Path('verify.host')
    if meta.exists():
        assert json.loads(meta.read_text())['binaries'] == run.PINS
    else:
        meta.write_text(json.dumps(run.host()))
    rows = {r['name']: r for r in run.rows()}
    old = {(r['image'], r['key']): r for r in read('p0.jsonl')}
    cells = [(i, k) for i, k in old if k.startswith('b-balanced-')]
    assert len(cells) == 819
    results = Path('verify.jsonl')
    done = {(r['image'], r['key']) for r in read(results)} if results.exists() else set()
    with tempfile.TemporaryDirectory(dir='.') as td, results.open('a') as log:
        tmp = Path(td)
        for i, k in sorted(cells, key=lambda c: rows[c[0]]['split'] != 'development'):
            if (i, k) in done:
                continue
            r = capture('memo', rows[i], k, tmp, oxide=True)
            for field in ('size', 'cap', 'stream', 'self', 'oracle', 'metrics'):
                assert r[field] == old[i, k][field], (i, k, field, r[field], old[i,k][field])
            print(json.dumps(r), file=log, flush=True)
    with tempfile.TemporaryDirectory(dir='.') as td, open('control.jsonl', 'w') as log:
        tmp = Path(td)
        for i in run.A9:
            for k in ('b-fast-1.0', 'q-fast-85', 'q-balanced-85'):
                cmd = command('memo', rows[i], k, tmp)
                cmd[-1].unlink(missing_ok=True)
                assert run.sha(rows[i]['path']) == rows[i]['sha256']
                r = run.invoke(cmd, 4)
                assert not r['rc'] and run.sha(cmd[-1]) == old[i, k]['stream'], (i, k, r)
                print(json.dumps(dict(image=i, key=k, stream=run.sha(cmd[-1]))), file=log, flush=True)


if __name__ == '__main__':
    validate(sys.argv[1])
