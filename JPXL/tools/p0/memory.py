"""Peak RSS audit separate from wall timing. Read only matched, calibrated streams."""
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile

from run import check, cmd, health, host, rows, sha, PINS

TOOL=Path('time-tool/usr/bin/time')

def samples(source):
    records=list(map(json.loads,Path(source).read_text().splitlines()))
    for result in records:
        if result['phase']!='summary' or 'error' in result:
            continue
        hashes={}
        for r in records:
            if r.get('image')==result['image'] and r['phase']=='calibrate' and r['ok']:
                hashes[r['key']]=r['stream']
        yield result['image'],result['key'],result['ref'],hashes

def main():
    check()
    by_name={r['name']:r for r in rows()}
    os.sched_setaffinity(0,range(4))
    output=Path('memory.jsonl')
    done=set()
    if output.exists():
        done={(r['source'],r['image'],r['iteration']) for r in map(json.loads,output.read_text().splitlines())}
    Path('memory.host').write_text(json.dumps(dict(host(),time_tool=sha(TOOL))))
    with tempfile.TemporaryDirectory(dir='.') as tmp,output.open('a') as f:
        path=Path(tmp,'out.jxl')
        mem=Path(tmp,'rss')
        for source in ['times.jsonl','extended.jsonl']:
            for name,a,b,hashes in samples(source):
                src=by_name[name]
                print(source,name,a,b,flush=True)
                for index,key in enumerate([a,b,b,a,b,a,a,b]*3):
                    if (source,name,index) in done:
                        continue
                    args=cmd(src['path'],path,key,4)
                    assert sha(args[0])==PINS[Path(args[0]).name]
                    assert sha(src['path'])==src['sha256']
                    path.unlink(missing_ok=True)
                    sp.run([TOOL,'-f','%M','-o',mem,*args],capture_output=True,check=True)
                    assert sha(path)==hashes[key]
                    result=dict(image=name,key=key,source=source,iteration=index,
                                peak_kib=int(mem.read_text()),stream=hashes[key],**health())
                    print(json.dumps(result),file=f,flush=True)
    print('RSS_OK',flush=True)

if __name__=='__main__':
    main()
