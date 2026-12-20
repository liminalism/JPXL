"""Trace quality decisions separately from acceptance timing on high-memory Colab."""
import json
import sys
from pathlib import Path
import tempfile

import run


def records(path):
    with open(path) as f:
        yield from map(json.loads, f)


def configure(binary):
    run.check()
    run.PINS[binary] = run.sha(binary)
    assert run.sha('p1') == '812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af'
    original = run.cmd

    def cmd(*args):
        args = original(*args)
        args[0] = './' + binary
        return args

    run.cmd = cmd


def capture(binary, name, panel, effort):
    configure(binary)
    old = {(r['image'], r['key']): r for r in records('p0.jsonl') if r['key'].startswith('q-')}
    rows = {r['name']: r for r in run.rows()}
    cases = [(i,k) for i,k in old if effort in k and (panel=='all' or rows[i]['split']=='development')]
    cases.sort(key=lambda c: (c[0] not in run.B8, c[1].split('-')[-1]!='85', rows[c[0]]['width']*rows[c[0]]['height']))
    Path(name+'.host').write_text(json.dumps(run.host()))
    with tempfile.TemporaryDirectory(dir='.') as td, open(name+'.jsonl','x') as out:
        for i,k in cases:
            if panel == 'screen' and not k.endswith('-85'):
                continue
            known = old[i,k]['stream'] if binary == 'p1' else None
            r = run.run(rows[i], k, Path(td), trace=True, known=known)
            if 'trace' in r:
                r['trace'] = json.loads(r['trace'])
            if known and r['ok']:
                r['metrics'] = old[i,k]['metrics']
            print(json.dumps(r, separators=(',',':')),file=out,flush=True)
            assert r['ok'], (i,k,r['log'][:300])


if __name__ == '__main__':
    capture(*sys.argv[1:])
