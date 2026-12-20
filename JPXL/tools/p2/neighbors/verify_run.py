"""Final Colab receipt checks and strict internal-score sensitivity."""
import csv
from pathlib import Path

from fitting import OFFSETS, configure
from summarize_neighbors import (choice, load_rows, panels, qualifies, save, validate)
from time_neighbors import differences


def read(name):
    with open(name + '.csv') as f:
        return list(csv.DictReader(f))


def sensitivity(label, groups):
    strict, one = 0, 0
    for g in groups:
        floor = max(g['production']['internal'], g['zero']['internal'])
        keep = [k for k in OFFSETS if qualifies(g, k) and g[k]['internal'] >= floor]
        strict += bool(keep)
        one += any(g[k]['probes']==1 for k in keep)
    return dict(panel=label, requests=len(groups), fewer=strict, new_one=one)


def verify():
    configure()
    data = load_rows('sweep.csv')
    validate(data)
    assert len(read('sweep')) == 1890
    chosen = {key:choice(g) for key,g in data.items() if choice(g)}
    repeats, blocks = read('repeat'), read('timings')
    assert len(repeats)==3*len(chosen) and len(blocks)==4*len(chosen)
    for r in repeats:
        key = r['image'], int(r['q'])
        assert r['arm'] in (chosen[key], 'production', 'zero')
        ref = data[key][r['arm']]
        assert ref['sha']==r['sha'] and ref['djxl']==r['djxl']
        assert ref['independent']==float(r['independent'])
    for b in blocks:
        key = b['image'], int(b['q'])
        assert b['offset']==chosen[key] and b['control'] in ('production','zero')
        assert b['a_sha']==data[key][b['control']]['sha']
        assert b['b_sha']==data[key][b['offset']]['sha']
    assert len(list(differences(blocks)))==len(chosen)
    save('strict', (sensitivity(name, groups) for name,groups in panels(data)))
    assert all(Path(p+'.log').read_text().strip().endswith('COMPLETE') for p in
               ('prod11','pilot11','gates11','sweep11','outcome11'))
    print('verified all offsets, controls and matched measurements')


if __name__ == '__main__':
    verify()
