"""Time preselected probe reductions against production and fixed zero."""
import csv
from pathlib import Path
import tempfile

import numpy as np
from fitting import configure, encode, panel, SMALL
from summarize_neighbors import choice, load_rows, save, validate
from summary_replan import wall


def measure(group, r, m, q, tmp):
    selected = choice(group)
    assert selected is not None
    arms = dict(A='production', B=selected, C='zero')
    for order in ('ABCCBA','CBAABC'):
        times = {k:[] for k in arms}
        for key in order:
            arm = arms[key]
            out = encode(r, m, arm, tmp)
            assert out['stream'] == group[arm]['sha']
            times[key].append(out)
        for key in ('A', 'C'):
            a, b = times[key], times['B']
            yield dict(image=r['image'], family=m['family'], q=q, order=order,
                       area=group['zero']['area'], one=int(group[selected]['probes']==1),
                       control=arms[key], offset=selected,
                       a1_ns=a[0]['ns'], a2_ns=a[1]['ns'], b1_ns=b[0]['ns'], b2_ns=b[1]['ns'],
                       a_peak_kib=max(s['rss'] for s in a), b_peak_kib=max(s['rss'] for s in b),
                       a_sha=a[0]['stream'], b_sha=b[0]['stream'])


def write_samples(data):
    path = Path('timings.csv')
    with tempfile.TemporaryDirectory(dir='.') as tmp, path.open('x') as f:
        started = False
        for r,m,q in panel():
            group = data[r['image'],q]
            if choice(group) is None:
                continue
            for sample in measure(group,r,m,q,Path(tmp)):
                if not started:
                    w = csv.DictWriter(f, list(sample), lineterminator='\n')
                    w.writeheader()
                    started = True
                w.writerow(sample)
            f.flush()


def summarize(samples):
    for arm in ('production','zero'):
        rows = [r for r in samples if r['control']==arm]
        for name, subset in [('all', rows), ('one', [r for r in rows if int(r['one'])]),
                             ('small', [r for r in rows if int(r['area'])<SMALL]),
                             ('large', [r for r in rows if int(r['area'])>=SMALL])]:
            if subset:
                yield wall(arm+'_'+name, subset)


def differences(samples):
    for image,q in sorted({(r['image'], r['q']) for r in samples}):
        case = [r for r in samples if r['image']==image and r['q']==q]
        assert len(case)==4
        result = dict(image=image, q=q, offset=case[0]['offset'], one=case[0]['one'])
        for control in ('production','zero'):
            rows = [r for r in case if r['control']==control]
            assert {r['order'] for r in rows}=={'ABCCBA','CBAABC'}
            diff = [(int(r[f'a{i}_ns'])-int(r[f'b{i}_ns']))/1e6
                    for r in rows for i in (1,2)]
            result[control+'_saved_ms'] = np.median(diff)
            result[control+'_wins'] = sum(d > 0 for d in diff)
        result['median_both'] = int(min(result['production_saved_ms'],result['zero_saved_ms'])>0)
        result['faster_both'] = int(min(result['production_wins'],result['zero_wins']) >= 3)
        yield result


if __name__ == '__main__':
    configure()
    data = load_rows('sweep.csv')
    validate(data)
    write_samples(data)
    with open('timings.csv') as f:
        samples = list(csv.DictReader(f))
    assert len(samples) == 4*sum(choice(g) is not None for g in data.values())
    if samples:
        save('time_summary', summarize(samples))
        results = list(differences(samples))
        save('time_deltas', results)
        print('selected / faster vs both', len(results), sum(r['faster_both'] for r in results))
