"""Hash-checked untraced release comparisons. No concurrent builds or scoring."""
import csv
import json
from pathlib import Path
import sys
import tempfile

import run
from cases import SMALL, configure, encode, panel

configure()
assert sys.argv[1:] in ([], ['--repeat-q85'])
repeat = bool(sys.argv[1:])
if not repeat:
    Path('replan.host').write_text(json.dumps(run.host(), indent=2))
output = 'repeat.csv' if repeat else 'paired.csv'
with tempfile.TemporaryDirectory(dir='.') as tmp, open(output,'x') as f:
    writer = csv.writer(f, lineterminator='\n')
    writer.writerow(('control image family q area screen reused order '
                     'a1_ns b1_ns b2_ns a2_ns a_peak_kib b_peak_kib sha').split())
    for control in (('cursor',) if repeat else ('cursor','p1')):
        n = 0
        for r,m,screen,area,q in panel():
            # Incremental control covers the screen's smaller images at all
            # targets plus all small Q85. P1 gets the regular Q85 screen.
            if control == 'p1' or repeat:
                if not (screen and q == 85):
                    continue
            elif not ((screen and (q == 85 or area < SMALL)) or (q == 85 and area < SMALL)):
                continue
            reused = sum(p['kind']=='pixel' and p['structure']=='reuse'
                         for p in r['trace']['probes'])
            both_orders = repeat or (control=='cursor' and area<SMALL)
            for order in (['ABBA','BAAB'] if both_orders else ['ABBA']):
                times, peaks = {'A':[], 'B':[]}, {'A':[], 'B':[]}
                for side in order:
                    health = run.health()
                    assert not health['swap'] and health['available'] >= 8*2**30
                    binary = control if side=='A' else 'optimized'
                    trial = encode(binary, m, r['key'], Path(tmp), known=r['stream'])
                    times[side].append(trial['ns'])
                    peaks[side].append(trial['rss'])
                writer.writerow([control,r['image'],m['family'],q,area,int(screen),reused,order,
                                 times['A'][0], *times['B'],times['A'][1],
                                 max(peaks['A']),max(peaks['B']),r['stream']])
                f.flush()
            n += 1
            if n%40==0:
                print(control,n,flush=True)
        print('complete', control,n,flush=True)
