"""Byte-identity controls against P0's externally verified stream hashes."""
import csv
from pathlib import Path
import tempfile

import run
from compare import command, pin, read


def controls():
    run.check()
    pin('memo')
    rows = {r['name']: r for r in run.rows()}
    lossy = list(read('p0.jsonl'))
    lossless = list(read('lossless.jsonl')) + list(read('supplement.jsonl'))
    with tempfile.TemporaryDirectory(dir='.') as td, open('control-grid.csv', 'w') as log:
        writer = csv.writer(log, lineterminator='\n')
        writer.writerow(['image', 'key', 'size', 'sha256'])
        for prefix, data in [('m-', lossless), ('q-balanced-', lossy),
                             ('b-fast-', lossy), ('q-fast-', lossy)]:
            n = 0
            for r in data:
                i, k = r['image'], r['key']
                if not k.startswith(prefix) or not r['ok']:
                    continue
                assert run.sha(rows[i]['path']) == rows[i]['sha256']
                cmd = command('memo', rows[i], k, Path(td))
                cmd[-1].unlink(missing_ok=True)
                result = run.invoke(cmd, 4)
                assert not result['rc'] and run.sha(cmd[-1]) == r['stream'], (i, k, result)
                writer.writerow([i, k, r['size'], r['stream']])
                log.flush()
                n += 1
            print(prefix, n, flush=True)


if __name__ == '__main__':
    controls()
