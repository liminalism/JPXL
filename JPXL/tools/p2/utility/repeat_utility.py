"""Rescore both sides of every supported screen correction on this host."""
from pathlib import Path
import tempfile

from analyze import unpack
from matched_functions import save
import run
from screen import configure, invoke
from summary_replan import read

configure()
images = {m['name']:m for m in run.rows() if m['split'] == 'development'}
rows = []
with tempfile.TemporaryDirectory(dir='.') as tmp:
    for r in read('screen'):
        if not int(r['supported']):
            continue
        key = 'q-balanced-' + r['q']
        for mode, prefix, field in [('optimized', 'base_', 'fresh'), ('audit', '', 'score')]:
            m = images[r['image']]
            result = invoke(mode, m, key, Path(tmp), trace=True)
            actual = unpack(result, m)
            assert result['stream'] == r[prefix + 'sha']
            assert result['oracle'] == r[prefix + 'djxl']
            assert actual['independent'] == float(r[field])
            rows.append(dict(image=r['image'], q=r['q'], mode=mode,
                             independent=actual['independent'], sha=result['stream'],
                             djxl=result['oracle']))
save('repeat.csv', rows)
