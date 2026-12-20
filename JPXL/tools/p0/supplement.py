"""Separate lossless coverage supplement. No change to primary weights."""
from pathlib import Path

from run import check, grid, host, rows
import json


NAMES = ('edge_arch_1024', 'edge_bike_1024', 'diag_schematic', 'diff_noise')


if __name__ == '__main__':
    check()
    Path('supplement.host').write_text(json.dumps(host()))
    grid('lossless', [r for r in rows() if r['name'] in NAMES], Path('supplement.jsonl'))
