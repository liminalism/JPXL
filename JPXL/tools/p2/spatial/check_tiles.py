"""Check every Q85 family's native core against full-frame reconstructions."""
from spatial import Path, configure, joined, encode, readout, tempfile, write

configure()
rows=[]
with tempfile.TemporaryDirectory(dir='.') as d:
    for item,prior in joined():
        if item[3]!=85:
            continue
        out=encode(item,'tile_2pt',Path(d),trace=True,check=True)
        v=readout(item,prior,'tile_2pt',out)
        rows.append(v)
        print(len(rows),v['image'],v['effort'],v['k'],v['selected'],flush=True)
assert len(rows)==126 and sum(v['selected'] for v in rows)>0
write(Path('parity.csv'),rows)
