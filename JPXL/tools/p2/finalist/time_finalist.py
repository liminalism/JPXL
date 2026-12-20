"""Untimed selection, mirrored runs, then paired median ratios by family."""
import tempfile
from pathlib import Path
from statistics import median

from analyze_finalist import eligible, identify, read_all
from finalist import EFFORTS, configure, encode, panel, records, write
from summary_replan import wall


def schedule(item,g):
    _,_,_,q = item
    if q==85:
        yield 'Q85', 'oracle_zero', 'zero'
    if identify(g)['cause']=='B':
        yield 'cap', 'oracle_unclamped', 'oracle_zero'


def measure(item,g,tag,trial,other,tmp):
    r,m,e,q = item
    arms = dict(A='production', B=trial, C=other)
    z = g['zero']
    # Rotate the center pair too. Each arm visits each position once.
    for order in ('ABCCBA','BCAACB','CABBAC'):
        samples = {k:[] for k in arms}
        for key in order:
            arm = arms[key]
            winner = z['winner'] if arm.startswith('oracle') else None
            v = encode(item,arm,winner,tmp,False)
            assert v['stream']==g[arm]['sha']
            samples[key].append(v)
        for key in ('A','C'):
            control = arms[key]
            a,b = samples[key],samples['B']
            yield dict(panel=tag, image=r['image'], family=m['family'], effort=e, q=q,
                       order=order, trial=trial, control=control, area=z['area'],
                       eligible=int(eligible(g[trial],g['production'],z)),
                       identical=int(g[trial]['sha']==g['production']['sha']),
                       repeat=int(z['probes']>1), one=int(g[trial]['probes']==1),
                       a1_ns=a[0]['ns'],a2_ns=a[1]['ns'],b1_ns=b[0]['ns'],b2_ns=b[1]['ns'],
                       a_peak_kib=max(x['rss'] for x in a), b_peak_kib=max(x['rss'] for x in b),
                       a_sha=a[0]['stream'], b_sha=b[0]['stream'])


def timing(data):
    root = Path('times12')
    root.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        for i,(item,g) in enumerate(zip(panel(),data,strict=True)):
            for tag,trial,other in schedule(item,g):
                path = root/f'{i:03d}-{tag}.csv'
                if not path.exists():
                    write(path,measure(item,g,tag,trial,other,Path(tmp)))
                    print(i, tag, item[0]['image'], item[2],flush=True)
                block = records(path)
                assert len(block)==6
                for r in block:
                    assert r['a_sha']==g[r['control']]['sha'] and r['b_sha']==g[trial]['sha']
                rows.extend(block)
    write(Path('timings.csv'),rows)
    return rows


def report(rows):
    for e,tag,control in sorted({(r['effort'],r['panel'],r['control']) for r in rows}):
        samples = [r for r in rows if (r['effort'],r['panel'],r['control'])==(e,tag,control)]
        for name,part in [('all',samples), ('preserving',[r for r in samples if int(r['eligible'])]),
                          ('same',[r for r in samples if int(r['identical'])]),
                          ('repeats',[r for r in samples if int(r['repeat'])])]:
            if not part:
                continue
            diffs = {}
            for r in part:
                a = diffs.setdefault((r['image'],r['q']),[])
                a.extend(int(r[f'a{i}_ns'])-int(r[f'b{i}_ns']) for i in (1,2))
            assert all(len(ds)==6 for ds in diffs.values())
            yield dict(effort=e,control=control,subset=name,
                       majority=sum(sum(x>0 for x in d)>=4 for d in diffs.values()),
                       positive=sum(median(d)>0 for d in diffs.values()),
                       **wall(tag,part))


if __name__ == '__main__':
    configure()
    write(Path('time_summary.csv'),report(timing(read_all())))
