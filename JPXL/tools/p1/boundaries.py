"""Compare the CLI to frozen 0.4 close to floor and cap, plus saturation."""
import json
import re
import tempfile
from pathlib import Path

import run
from compare import pin


def check(src, cap, binary):
    out = src.with_suffix('.jxl')
    out.unlink(missing_ok=True)
    args = ['./' + binary, 'encode', '--threads', '4', '--effort', 'balanced',
            '--target-bytes', str(cap), src, out]
    result = run.invoke(args, 4)
    if result['rc']:
        match = re.search(r'the floor is (\d+)', result['log'])
        assert match and not out.exists() and int(match[1]) > cap, result
        return dict(floor=int(match[1]))
    size = out.stat().st_size
    assert size <= cap
    return dict(size=size, stream=run.sha(out))


def boundaries():
    run.check()
    pin('memo')
    with tempfile.TemporaryDirectory(dir='.') as td:
        for w, h in ((64, 64), (321, 259)):
            src = Path(td) / 'in.ppm'
            data = bytes((x * 5 + y * 9 + c * 71) % 256
                         for y in range(h) for x in range(w) for c in range(3))
            src.write_bytes(f'P6\n{w} {h}\n255\n'.encode() + data)

            def compare(cap):
                base = check(src, cap, 'jp')
                new = check(src, cap, 'memo')
                assert new == base, (cap, base, new)
                print(json.dumps(dict(width=w, height=h, cap=cap, **new)), flush=True)
                return new

            floor = compare(1)['floor']
            sample = compare(w * h // 2)['size']
            for point in (floor, sample):
                for offset in (-1, 0, 1):
                    compare(point + offset)
            compare(1 << 28)


if __name__ == '__main__':
    boundaries()
