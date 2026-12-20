"""Local acceptance width and a separate sensitivity at the original seed."""
import math
from pathlib import Path
import tempfile

from analyze_finalist import eligible, intact, read_all
from finalist import configure, encode, panel, records, traced, verify_stream, write


def fraction(a, b, low, high):
    # Fraction of a linear score segment lying inside the closed interval.
    if a==b:
        return float(low<=a<=high)
    x,y = sorted((a,b))
    return max(0,min(y,high)-max(x,low))/(y-x)


def profile(g):
    z = g['zero']
    q = z['q']
    x = [math.log2(z[k]) for k in ('low_scale','final_scale','high_scale')]
    y = [z[k] for k in ('low_score','internal','high_score')]
    row = {k:z[k] for k in ('image','family','effort','q','band','full_band')}
    row.update(window_oct=x[2]-x[0], low=y[0], center=y[1], high=y[2])
    for k,cap in [('normal',z['band']), ('wide',z['full_band'])]:
        row[k+'_oct'] = sum((x[i+1]-x[i])*fraction(y[i],y[i+1],q,q+cap)
                           for i in (0,1))
        row[k+'_edge'] = int(any(q<=s<=q+cap for s in (y[0],y[2])))
    return row


def exposed(z):
    return z['band'] < z['first_score']-z['q'] <= z['full_band']


def original_seed(item,g,tmp):
    a,z = g['production'],g['zero']
    arm = 'oracle_unclamped'
    out = encode(item,arm,z['predicted'],tmp,True)
    row = traced(item,arm,out)
    assert row['first']==z['predicted'] and row['anchor']==z['anchor']
    assert row['first_score']==z['first_score'] and row['band']==z['full_band']
    row.update(verify_stream(out,item[1],tmp))
    for v in g.values():
        if v['sha']==row['sha']:
            assert all(v[k]==row[k] for k in ('self_decode','djxl','independent'))
    row.update(arm='wide_at_prediction',control_probes=z['probes'],
               same_as_winner=int(z['winner']==z['predicted']),
               vs_zero=row['size']-z['size'], vs_prod=row['size']-a['size'],
               score_vs_zero=row['independent']-z['independent'],
               score_vs_prod=row['independent']-a['independent'],
               preserved=int(intact(row,a,z)), strict=int(eligible(row,a,z)))
    return row


def sensitivity(data):
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        for item,g in zip(panel(),data,strict=True):
            if exposed(g['zero']):
                yield original_seed(item,g,Path(tmp))


if __name__ == '__main__':
    configure()
    data = read_all()
    write(Path('bands.csv'),[profile(g) for g in data])
    write(Path('cap_at_prediction.csv'),sensitivity(data))
