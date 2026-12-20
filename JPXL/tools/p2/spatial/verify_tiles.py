"""Final receipt checks on the pinned host. No additional test inputs."""
from collections import Counter
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from spatial import ARMS, configure, encode, joined, key, metrics, records, run, write
from analyze_tiles import data, tables
from guard import attempt, folds, gap_rows, guard_curves, guard_summary, pairs
from timing import ORDERS, summary


def compare(name,rows):
    assert records(name+'.csv')==[{k:str(v) for k,v in r.items()} for r in rows], name


def check_timing(matrix):
    parity={key(v):v for v in records('parity.csv')}
    assert len(parity)==126
    expected=Counter()
    for g in matrix:
        a=g['production']
        if a['q']==85:
            v=parity[key(a)]
            assert v['sha']==g['tile_2pt']['sha']
            for arm in ARMS[1:]:
                for order in ORDERS:
                    expected[key(a),arm,order,a['sha'],g[arm]['sha']]+=1
    rows=records('timings.csv')
    assert Counter((key(r),r['arm'],r['order'],r['a_sha'],r['b_sha']) for r in rows)==expected
    assert len(rows)==756 and all(int(v[k])>0 for v in rows for k in ('a1_ns','a2_ns','b1_ns','b2_ns'))
    compare('time_summary',summary(rows))


def selected(matrix,ab):
    # New floor crossings plus the worst signed deficit at each preset/arm/target.
    extra=set()
    worst={}
    for g,(a,h) in zip(matrix,ab,strict=True):
        for arm,v in [(k,g[k]) for k in ARMS[1:]]+[('guard',h)]:
            if arm=='guard' and a['q']<=87:
                continue
            token=key(a),arm
            if v['independent']<v['q']<=a['independent']:
                extra.add(token)
            group=(v['effort'],v['q'],arm)
            worst[group]=min(worst.get(group,(math.inf,token)),(v['independent'],token))
    return extra|{v[1] for v in worst.values()}


def repeat(matrix,ab,items,params):
    todo=selected(matrix,ab)
    with TemporaryDirectory(dir='.') as d:
        for (item,_),g,(a,h) in zip(items,matrix,ab,strict=True):
            for arm in (*ARMS[1:],'guard'):
                if (key(a),arm) not in todo:
                    continue
                if arm=='guard':
                    ref=h
                    v=attempt(item,params[key(a)],Path(d))
                else:
                    ref=g[arm]
                    out=encode(item,arm,Path(d))
                    v=dict(sha=out['sha'],size=out['size'],**metrics(out,item[1],item[3]))
                assert all(v[k]==ref[k] for k in ('sha','size','self_decode','djxl','independent','djxl_internal'))
                assert str(v['self_score'])==str(ref['self_score'])
                yield dict(image=a['image'],effort=a['effort'],q=a['q'],arm=arm,
                           sha=v['sha'],self_decode=v['self_decode'],djxl=v['djxl'],
                           independent=v['independent'],djxl_internal=v['djxl_internal'])


def verify():
    configure()
    items=joined()
    matrix=data()
    for label,rows in tables(matrix):
        compare(label,rows)
    check_timing(matrix)
    params=list(folds(list(gap_rows(matrix,items))))
    compare('gaps',params)
    ab=list(pairs(matrix))
    compare('guard_bd',guard_curves(ab))
    compare('guard_summary',guard_summary(ab))
    for name in ('prod','final','gates','parity','sweep','timing','guard'):
        assert Path(name+'13.log').read_text(errors='replace').strip().endswith('COMPLETE'),name
    run.PINS['guard']=Path('guard.sha').read_text().split()[0]
    run.check()
    path=Path('recheck.csv')
    if not path.exists():
        write(path,list(repeat(matrix,ab,items,{key(r):r for r in params})))
    repeated=records(path)
    assert {(key(r),r['arm']) for r in repeated}==selected(matrix,ab)
    for v in repeated:
        idx=next(i for i,g in enumerate(matrix) if key(g['production'])==key(v))
        ref=ab[idx][1] if v['arm']=='guard' else matrix[idx][v['arm']]
        assert all(str(ref[k])==v[k] for k in ('sha','self_decode','djxl','independent','djxl_internal'))
    print('verified',len(matrix),'fitting cells and',len(repeated),'repeat checks')


if __name__=='__main__':
    verify()
