"""Repeat both decodes and scores on all changed initial quantizers."""
import json
from pathlib import Path
import tempfile

from analyze import unpack
from cases import encode
from check_gate import configure
from matched_functions import save
from summary_replan import read
import run

configure()
assert run.host()['host'] == json.loads(Path('host9.json').read_text())['host']
images = {m['name']: m for m in run.rows() if m['split'] == 'development'}
rows = []
with tempfile.TemporaryDirectory(dir='.') as tmp:
    for r in read('score9'):
        if not int(r['correct']):
            continue
        key = 'q-balanced-' + r['q']
        for binary, prefix, field in [('optimized', 'base_', 'fresh'), ('pilot9', '', 'score')]:
            data = encode(binary, images[r['image']], key, Path(tmp), trace=True)
            data['trace'] = json.loads(data['trace'])
            measured = unpack(data, images[r['image']])
            assert data['stream'] == r[prefix + 'sha']
            assert data['oracle'] == r[prefix + 'djxl']
            assert measured['independent'] == float(r[field])
            rows.append(dict(image=r['image'], q=r['q'], binary=binary,
                             independent=measured['independent'], djxl=data['oracle']))
save('repeat9.csv', rows)
