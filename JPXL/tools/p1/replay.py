"""Reproduce frozen CLI decisions, separately from uninstrumented timing."""
import json
import tempfile

import run
from pathlib import Path

run.check()
rows={r['name']:r for r in run.rows()}
old={(r["image"],r["key"]):r for r in map(json.loads,open("p0trace.jsonl"))}
with tempfile.TemporaryDirectory(dir=".") as td, open("replay.jsonl","w") as f:
    for i in run.A9:
        for b in run.BPP:
            k=f'b-balanced-{b}'
            r=run.run(rows[i],k,Path(td),trace=True,known=old[i,k]["stream"])
            print(json.dumps(r),file=f,flush=True)
            assert r["ok"] and r['log'].splitlines()[1:]==old[i,k]['log'].splitlines()[1:], r
