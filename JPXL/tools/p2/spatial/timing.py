"""Six time samples per arm, rotating both edge and middle positions."""
from collections import defaultdict
from statistics import median
from pathlib import Path
from tempfile import TemporaryDirectory

from spatial import ARMS, configure, joined, encode, key, records, write
from summary_replan import wall

ORDERS = ('ABCCBA','BCAACB','CABBAC')


def rotated(item,expected,tmp):
    src,m,e,q=item
    for order in ORDERS:
        samples=defaultdict(list)
        for letter in order:
            arm=ARMS[ord(letter)-65]
            out=encode(item,arm,tmp)
            assert out['sha']==expected[arm]['sha']
            samples[arm].append(out)
        for arm in ARMS[1:]:
            a,b=samples['production'],samples[arm]
            v=expected[arm]
            yield dict(image=src['image'],family=m['family'],effort=e,q=q,arm=arm,
                       order=order,area=m['width']*m['height'],
                       moved=int(v['start']!=v['original']),one=int(v['probes']=='1'),
                       a1_ns=a[0]['ns'],a2_ns=a[1]['ns'],b1_ns=b[0]['ns'],b2_ns=b[1]['ns'],
                       a_sha=a[0]['sha'],b_sha=b[0]['sha'],a_peak_kib=max(x['rss'] for x in a),
                       b_peak_kib=max(x['rss'] for x in b))


def measure():
    root=Path('timing13')
    root.mkdir(exist_ok=True)
    expected=defaultdict(dict)
    for v in records('sweep.csv'):
        expected[key(v)][v['arm']]=v
    with TemporaryDirectory(dir='.') as d:
        for i,(item,_) in enumerate(joined()):
            src,m,e,q=item
            if q!=85:
                continue
            path=root/f'{i:03d}.csv'
            if not path.exists():
                write(path,rotated(item,expected[src['image'],e,q],Path(d)))
                print(i,src['image'],e,flush=True)
            yield from records(path)


def summary(rows):
    for e in ('fast','balanced'):
        for arm in ARMS[1:]:
            g=[r for r in rows if r['effort']==e and r['arm']==arm]
            for name,part in [('all',g),('small',[r for r in g if int(r['area'])<512**2]),
                              ('large',[r for r in g if int(r['area'])>=512**2]),
                              ('moved',[r for r in g if int(r['moved'])]),
                              ('kept',[r for r in g if not int(r['moved'])])]:
                if not part:
                    continue
                pairs=defaultdict(list)
                for r in part:
                    pairs[r['family']].extend((int(r[f'b{i}_ns'])-int(r[f'a{i}_ns']))/1e6
                                               for i in (1,2))
                assert all(len(d)==6 for d in pairs.values())
                yield dict(effort=e,arm=arm,majority=sum(sum(t<0 for t in x)>=4
                                                         for x in pairs.values()),
                           delta_ms=median(median(x) for x in pairs.values()),**wall(name,part))


if __name__=='__main__':
    configure()
    samples=list(measure())
    assert len(samples)==126*6
    write(Path('timings.csv'),samples)
    write(Path('time_summary.csv'),summary(samples))
