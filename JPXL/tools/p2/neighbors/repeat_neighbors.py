"""Independent score and cover repeats for all pairs selected for timing."""
from pathlib import Path
import tempfile

from fitting import configure, panel
from summarize_neighbors import choice, load_rows, save, validate
from sweep import traced, verify_stream


def repeats(data, tmp):
    for case in panel():
        r, m, q = case
        group = data[r['image'], q]
        selected = choice(group)
        if selected is None:
            continue
        cache = {}
        for arm in ('production', 'zero', selected):
            ref = group[arm]
            out, first, _, anchor = traced(case, arm, tmp)
            assert anchor == ref['anchor'] and out['stream'] == ref['sha']
            assert first['rung'] == ref['first']
            assert out['trace']['achieved_score'] == ref['internal']
            sha = ref['sha']
            if sha not in cache:
                cache[sha] = verify_stream(out, m, tmp)
            metric = cache[sha]
            assert metric['djxl'] == ref['djxl'] and metric['self_decode'] == ref['self_decode']
            assert metric['independent'] == ref['independent']
            yield dict(image=r['image'], q=q, arm=arm, sha=sha,
                       djxl=ref['djxl'], independent=metric['independent'])


if __name__ == '__main__':
    configure()
    data = load_rows('sweep.csv')
    validate(data)
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        results = list(repeats(data, Path(tmp)))
    assert len(results) == 3*sum(choice(g) is not None for g in data.values())
    save('repeat', results)
    print('repeat count', len(results))
