"""Rerun every distinct outcome on requests where any measured stream changed."""
from pathlib import Path
import tempfile

from analyze_finalist import number, read_all
from finalist import configure, encode, panel, records, verify_stream, write


def variants(item,group,changes):
    r,_,e,q = item
    z = group['zero']
    arms = [(v, v['arm'], z['winner'] if v['arm'].startswith('oracle') else None)
            for v in group.values()]
    if (e,r['image'],q) in changes:
        arms.append((changes[e,r['image'],q],'oracle_unclamped',z['predicted']))
    if len({v['sha'] for v,_,_ in arms})>1:
        seen = set()
        for v,arm,winner in arms:
            if v['sha'] not in seen:
                yield v,arm,winner
                seen.add(v['sha'])


def cap_cases():
    return {(v['effort'],v['image'],int(v['q'])):number(v)
            for v in records('cap_at_prediction.csv')}


def repeat(data):
    changes = cap_cases()
    with tempfile.TemporaryDirectory(dir='.') as d:
        tmp = Path(d)
        for item,g in zip(panel(),data,strict=True):
            for v,arm,winner in variants(item,g,changes):
                out = encode(item,arm,winner,tmp,False)
                assert out['stream']==v['sha'] and out['size']==v['size']
                scores = verify_stream(out,item[1],tmp)
                assert all(s==v[k] for k,s in scores.items())
                yield dict(effort=v['effort'],image=v['image'],q=v['q'],arm=v['arm'],
                           sha=out['stream'],size=out['size'],**scores)


if __name__ == '__main__':
    configure()
    rows = list(repeat(read_all()))
    write(Path('repeat.csv'),rows)
    print('reproduced',len(rows))
