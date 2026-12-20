"""Verify the completed Colab experiment, with no benchmark or fit rerun."""
from collections import Counter
import json
from pathlib import Path

from screen import configure
from summary_replan import read
from timing import digest
import run

configure()
host = json.loads(Path('eval.host').read_text())
assert run.host()['host'] == host['host']
assert run.host()['binaries'] == host['binaries']
assert all(run.sha(k) == v for k, v in host['binaries'].items())
labels = read('labels')
cases = [r for r in read('screen') if int(r['screen'])]
training, screening = [{r['family'] for r in panel} for panel in (labels, cases)]
assert len(labels) == 168 and len(training) == 56
assert len(cases) == 138 and len(screening) == 22 and not training & screening
assert all(m['split']=='development' for m in run.rows() if m['family'] in training | screening)
assert {int(b['q']) for b in read('targets') if b['collect']=='True'} == set(
    json.loads(Path('final.json').read_text())['enabled'])
index = {(r['image'], r['q']): r for r in cases}
for r in cases:
    assert bool(int(r['correct'])) == bool(int(r['collect']) and int(r['unbudgeted']))
    moved = int(r['correct'])
    assert r['active_sha'] == (r['sha'] if moved else r['base_sha'])
    if moved:
        assert float(r['bytes_pct']) <= 0 <= float(r['score_delta'])
        assert float(r['net_ms']) > 0 and float(r['risk']) <= .05
counts = Counter()
for r in read('paired'):
    case = index[r['image'], r['q']]
    assert r['a_sha'] == digest(r['control'], case)
    assert r['b_sha'] == digest(r['trial'], case)
    counts[r['image'], r['q'], r['control'], r['trial'], r['order']] += 1
assert len(counts) == 488 and max(counts.values()) == 1
assert len(read('repeat')) == 2*len(read('forecasts'))
for job in ('training10','buildpilot10','screen10','timing10','gates10','alt10','report10'):
    assert Path(job+'.log').read_text().strip().endswith('COMPLETE')
print('verified disjoint fitting, screen, decisions, hashes and same-host receipts')
