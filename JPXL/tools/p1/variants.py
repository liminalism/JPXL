"""Recreate the two discarded development binaries from copies of the source."""
import subprocess as sp
import tempfile
from pathlib import Path
import re

import run


def build(variant):
    with tempfile.TemporaryDirectory(dir='.') as td:
        sp.run(['tar', 'xzf', 'src.tar.gz', '-C', td], check=True)
        root = Path(td) / 'JPXL'
        src = root / 'crates/jpxl-encode-policy/src'
        if variant == 'cheap':
            path = src / 'rate.rs'
            text, n = re.subn(r'(let rescue_entropy = if reuse_entropy_model \{\s+)EntropySearch::Full',
                              r'\1EntropySearch::FinalFast', path.read_text())
            assert n == 2
        else:
            path = src / 'entropy.rs'
            start = '    // Step 4: C.2.2'
            end = '    // Step 5:'
            old = path.read_text()
            changed = Path('token.rs').read_text()
            text = old[:old.index(start)] + changed[changed.index(start):changed.index(end)] + old[old.index(end):]
        path.write_text(text)
        sp.run(['cargo', 'build', '--release', '--locked', '-p', 'jpxl-cli'], cwd=root, check=True)
        sp.run(['strip', '--strip-debug', '-o', variant, root / 'target/release/jpxl'], check=True)


if __name__ == '__main__':
    run.check()
    for name in ('cheap', 'losses'):
        build(name)
