"""Measure the cached plan share again. Never feed this timing to the pilot."""
import csv
import json
from pathlib import Path
import tempfile

import run
from cases import configure, encode, panel, SMALL
from phases import read

configure()
run.PINS['pricing'] = run.sha('pricing')
with tempfile.TemporaryDirectory(dir='.') as tmp, open('price9.csv', 'x') as f:
    w = csv.writer(f, lineterminator='\n')
    w.writerow('image family q probe ns render_ms'.split())
    n = count = ns = render = 0
    for r, m, screen, area, q in panel():
        if screen or area >= SMALL:
            continue
        n += 1
        data = encode('pricing', m, r['key'], Path(tmp), trace=True, known=r['stream'])
        plans = list(read(data['log']))
        probes = [p for p in json.loads(data['trace'])['probes'] if p['kind'] == 'pixel']
        assert len(plans) >= len(probes)
        for i, p in enumerate(probes):
            reused = p['structure'] == 'reuse'
            assert plans[i][0] == int(reused)
            if reused:
                count += 1
                ns += plans[i][-1]
                render += p['millis'] + .5
                w.writerow([r['image'], m['family'], q, i, plans[i][-1], p['millis']])
        f.flush()
    assert (n, count) == (336, 450)
    print(n, count, ns / 1e6, render, ns / (ns + render * 1e6))
