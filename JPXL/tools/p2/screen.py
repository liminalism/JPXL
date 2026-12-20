"""Development-only ablations. Work in a disposable Colab source extraction."""
import json
import os
from pathlib import Path
import sys
import tempfile

import run
from capture import configure, records


def build_probe():
    run.check()
    path = Path('JPXL/crates/jpxl-encode-policy/src/quality.rs')
    old = path.read_text()
    assert 'JPXL_P2' not in old
    Path('quality0.rs').write_text(old)
    text = old.replace('nav.probe(predicted, true)?;', '''
    let multiplier = std::env::var("JPXL_P2_SCALE").ok()
        .and_then(|s| s.parse::<f64>().ok()).unwrap_or(1.0);
    let predicted = rung_for_scale(ln_scale(predicted).exp() * multiplier);
    nav.local.predicted = Some(predicted);
    nav.probe(predicted, true)?;''')
    text = text.replace('nav.in_band(0)', '''nav.in_band(0) || (std::env::var_os("JPXL_P2_ACCEPT").is_some()
            && nav.probes.first().is_some_and(|p| p.feasible))''')
    assert text.count('JPXL_P2_') == 2
    path.write_text(text)


def screen(binary, output, effort, panel):
    configure(binary)
    info = {r['name']:r for r in run.rows()}
    keys = [(r['image'],r['key']) for r in records('p0.jsonl')
            if r['key'].startswith('q-'+effort+'-') and info[r['image']]['split']=='development']
    # Lock the small screen by family rank. No images from the botanical holdout.
    families = sorted(set(info[i]['family'] for i,k in keys))
    selected = set(families[::4])
    keys.sort(key=lambda c: (info[c[0]]['family'] not in selected,
                             info[c[0]]['width']*info[c[0]]['height'],c))
    with tempfile.TemporaryDirectory(dir='.') as td, open(output+'.jsonl','x') as f:
        for i,k in keys:
            if panel in ('small', 'score') and info[i]['family'] not in selected:
                continue
            if panel=='q85' and not k.endswith('-85'):
                continue
            row = info[i]
            if panel=='shadow' and (row['width']*row['height']>200000 or
                                    not k.endswith(('-50','-85','-95'))):
                continue
            if panel=='score':
                r=run.run(row,k,Path(td),trace=True)
            else:
                r=run.run(row,k,Path(td),trace=True,known='measure')
                r['ok']=r['rc']==0 and 'stream' in r
            if 'trace' in r:
                r['trace']=json.loads(r['trace'])
            print(json.dumps(r,separators=(',',':')),file=f,flush=True)
            assert r['ok'],(i,k,r['log'][:260])


if __name__ == '__main__':
    if sys.argv[1]=='build':
        build_probe()
    else:
        screen(*sys.argv[1:])
