"""Convert the isolated development probes to P1 tables on the Colab host."""
import csv
import re
from pathlib import Path

import run
from compare import CELLS, read
from timing import tail


def table(name, rows):
    with open(name + '.csv', 'w', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def fields(line):
    return dict(re.findall(r'(\w+)=([^ \n]+)', line))


def costs():
    rows = []
    for section in Path('prof.log').read_text().split('mode=vardct-rate')[1:]:
        lines = section.splitlines()
        mode, _, counts, fast, full, wf, ws = map(fields, lines[:7])
        # Internal writer counts are inside entropy training. Never add them twice.
        ms = float(mode['wall_ms_total'])
        plan = float(fast['plan_ms']) + float(full['plan_ms'])
        store = float(ws['store_ms'])
        count = float(wf['count_ms'])
        item = dict(bytes=int(mode['output_bytes']), wall_ms=ms, **counts)
        for phase, record in [('anchor', fast), ('full', full), ('writer_anchor', wf), ('writer_full', ws)]:
            item.update({phase + '_' + k: v for k, v in record.items()})
        item.update(unassigned_ms=round(ms-plan-store-count, 3),
                    full_entropy_pct=round(100*float(full['entropy_ms'])/ms, 3))
        rows.append(item)
    return rows


def summarize():
    run.check()
    costs_by_size = {r['bytes']: r for r in costs()}
    old = {(r['image'], r['key']): r for r in read('p0trace.jsonl')}
    grid = {(r['image'], r['key']): r for r in read('p0.jsonl')}
    traced = []
    profiles = []
    variants = []
    for name in ('replay', 'lower', 'same', 'final'):
        for r in read(name + '.jsonl'):
            i, k = r['image'], r['key']
            base = old[i, k]
            assert name == 'lower' or r['stream'] == base['stream'] == grid[i, k]['stream']
            cap = base['cap']
            lo = cap - max(8, int(cap*.02))
            log = r['log'].splitlines()
            controller = fields(log[1])
            probes = [dict(phase=line.split()[1], **fields(line)) for line in log if 'trace:' in line]
            best = max(int(p['bytes']) for p in probes if p['feasible'] == 'true')
            finals = [p for p in probes if p['phase'] == 'Final']
            first, correction = [int(p['bytes']) for p in finals[:2]] if len(finals) >= 2 else (int(controller['first_finalist_bytes']), 0)
            rescued = int(controller['fresh_rescues'])
            why = 'none'
            if rescued:
                why = 'above' if (correction or first) > cap else 'below'
                if not finals:
                    why = 'missing crossing'
            row = dict(image=i, key=k, cap=cap, lower=lo, **controller,
                       first_error=first-cap if first else '', correction_error=correction-cap if correction else '',
                       rescue_reason=why, best_feasible=best, selected=r['size'], in_band=r['size']>=lo,
                       wall_s=round(r['ns']/1e9, 6), sha256=r['stream'],
                       candidates=' '.join(f"{p['phase']}:{p['rung']}:{p['scale']}:{p['hf_mul']}:{p['bytes']}" for p in probes))
            if name == 'replay':
                traced.append(row)
                if r['size'] in costs_by_size:
                    profiles.append(dict(image=i, key=k, **costs_by_size[r['size']]))
            if rescued:
                reference = base['metrics']
                scores = r.get('metrics', reference)
                variants.append(dict(variant=name, tail=tail(i,k), **row,
                    builds=1+rescued, rss_kib=r['rss'], delta_bytes=r['size']-base['size'],
                    fill=r['size']/cap, ssim2=scores['ssimulacra2'],
                    delta_ssim2=round(scores['ssimulacra2']-reference['ssimulacra2'],6),
                    delta_butteraugli=round(scores['butteraugli']-reference['butteraugli'],6)))
    assert len(traced) == len(CELLS) and len(profiles) == 8 and len(variants) == 88
    table('trace', traced)
    table('profile', profiles)
    table('ablation', variants)
    print('better feasible', [(r['image'], r['key'], r['best_feasible']-r['selected']) for r in traced if r['best_feasible']>r['selected']])
    for name in ('replay', 'lower', 'same', 'final'):
        subset = [r for r in variants if r['variant']==name]
        print(name, '22,5,miss,mean,min', sum(r['wall_s'] for r in subset),
              sum(r['wall_s'] for r in subset if r['tail']), sum(not r['in_band'] for r in subset),
              sum(r['delta_ssim2'] for r in subset)/22, min(r['delta_ssim2'] for r in subset))
    for r in profiles:
        print(r['image'], r['key'], r['wall_ms'], r['full_entropy_pct'], r['unassigned_ms'])


if __name__ == '__main__':
    summarize()
