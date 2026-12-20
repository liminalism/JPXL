"""Replay non-P6 anchors with existing Modular counters on a disposable Colab checkout."""
import json
import os
from pathlib import Path
import subprocess as sp
import tempfile

from run import check, cmd, rows, sha


def main():
    check()
    # The regular bench command accepts only RGB8 P6. Build an auxiliary CLI
    # that brackets the public encode path, including its normal image reader.
    root = Path('/content/JPXL')
    cli = root / 'crates/jpxl-cli'
    manifest = cli / 'Cargo.toml'
    target = cli / 'src/p0_native.rs'
    assert not target.exists()
    source = (cli / 'src/main.rs').read_text()
    original = manifest.read_bytes()
    branch = '"encode" => cmd_encode(rest),'
    assert source.count(branch) == 1
    instrumented = source.replace(branch, '''"encode" => {
            jpxl_encode::lossless::set_plan_diagnostics_enabled(true);
            let result = cmd_encode(rest);
            let counters = jpxl_encode::lossless::last_plan_multiplicity();
            eprintln!("P0_DIAG {}", counters.summary_line());
            result
        },''')
    try:
        target.write_text(instrumented)
        manifest.write_bytes(original + b'\n[[bin]]\nname="p0-native"\npath="src/p0_native.rs"\n')
        sp.run(['cargo','build','--locked','--release','-p','jpxl-cli','--bin','p0-native'],
               cwd=root, check=True)
    finally:
        manifest.write_bytes(original)
        target.unlink(missing_ok=True)
    binary = root / 'target/release/p0-native'
    digest = sha(binary)
    info = {r['name']:r for r in rows()}
    os.sched_setaffinity(0,range(4))
    with tempfile.TemporaryDirectory(dir='.') as tmp, Path('native.jsonl').open('w') as f:
        for r in map(json.loads,Path('trace.jsonl').read_text().splitlines()):
            if 'unassigned' not in r:
                continue
            out = Path(tmp,'probe.jxl')
            out.unlink(missing_ok=True)
            src = info[r['image']]
            assert sha(src['path']) == src['sha256'] and sha(binary) == digest
            args = cmd(src['path'],out,r['key'],4)
            p = sp.run([binary,*args[1:]],check=True,text=True,capture_output=True)
            assert sha(out) == r['stream']
            diag = next(s for s in p.stderr.splitlines() if s.startswith('P0_DIAG '))
            print(json.dumps(dict(image=r['image'],key=r['key'],stream=sha(out),
                                  diagnostic_binary=digest,diag=diag)),file=f,flush=True)
    print('NATIVE_OK')


if __name__ == '__main__':
    main()
