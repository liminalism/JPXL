"""Apply the same fitting timer to every eligible development case after freeze."""
import json
from pathlib import Path
import tempfile

from cases import panel
from collect import collect, measure
from matched_functions import read
import run
from screen import configure


def alternatives():
    screen = read('screen.csv')
    proposals = read('prev/post.csv')
    for r, m, selected, _, q in panel():
        if not selected:
            continue
        key = ('balanced', r['image'], str(q))
        ref = screen[key]
        if int(ref['eligible']):
            o = dict(predicted=float(proposals[key]['sigma']))
            case = (r, m, o, q, None, bool(int(ref['supported'])))
            label = dict(image=r['image'], family=m['family'], q=q,
                         A_hash=ref['base_sha'], C_hash=ref['sha'])
            yield case, label


if __name__ == '__main__':
    configure()
    pins = json.loads(Path('training.host').read_text())['binaries']
    assert run.sha('teacher') == pins['teacher']
    run.PINS['teacher'] = pins['teacher']
    items = list(alternatives())
    assert len(items) == 54
    cols = 'image q family order0 order1'.split() + [a+str(j) for a in 'ABC' for j in range(4)]
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        collect('alternative_time.csv', items, cols, lambda t: (t[0][0]['image'], t[0][3]),
                lambda t, i: measure(t[0], t[1], Path(tmp), i))
