"""P0 instrumentation replay, excluded from encoder timings."""
import json
from pathlib import Path
import tempfile

from run import A9, BPP, PANEL, check, host, invoke, rows, run

def diagnose():
    check()
    by_name={row['name']:row for row in rows()}
    cases=list(PANEL.items())
    cases.extend((name,f'b-balanced-{bpp}') for name in A9 for bpp in BPP)
    cases.extend((name,'q-balanced-85') for name in A9)
    cases.extend([('diff_noise','m-1'),('nat_cafe','m-7')])
    filename=Path('trace.jsonl')
    done=set()
    if filename.exists():
        done={(r['image'],r['key']) for r in map(json.loads,filename.read_text().splitlines()) if r['ok']}
    Path('trace.host').write_text(json.dumps(host()))
    with tempfile.TemporaryDirectory(dir='.') as d,filename.open('a') as f:
        for name,key in dict.fromkeys(cases):
            if (name,key) in done:
                continue
            row=by_name[name]
            record=run(row,key,Path(d),trace=True)
            if name in PANEL and key==PANEL[name] or key.startswith('m-'):
                # The bench command only accepts RGB8 P6, so use encoder traces
                # for the native alpha/gray/16-bit paths without downconverting.
                if row['path'].endswith('.ppm') and not key.startswith('q-'):
                    if key.startswith('b-'):
                        mode='vardct-rate'
                        opts=['--lossy-preset',key.split('-')[1],'--bpp',key.split('-')[2]]
                    else:
                        mode='modular'
                        opts=['--effort',key.split('-')[1]]
                    record['stages']=invoke(['./jp','bench',mode,'--input',row['path'],
                                              '--iters','1','--threads','4','--diag',*opts],4)
                elif key.startswith('m-'):
                    record['unassigned']='Non-P6 input. Native encode time and RSS only.'
            print(json.dumps(record,separators=(',',':')),file=f,flush=True)
            print(name,key,record['ok'],flush=True)

if __name__=='__main__':
    diagnose()
