"""Separate setup from pixel work on the same Colab high-memory CPU."""
import csv
import json
from pathlib import Path
import sys
import tempfile

from capture import configure
from train import split
import run


def read(log):
    pending = None
    for line in log.splitlines():
        if line.startswith('rp_phases '):
            pending = [int(x) for x in line.split()[1:]]
        if line.startswith('rp_total '):
            assert pending is not None
            yield [*pending, int(line.split()[1])]
            pending = None


def run_panel(binary):
    configure(binary)
    with open(binary+'.csv','x') as f, tempfile.TemporaryDirectory(dir='.') as tmp:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(('image family q area index reused tables transforms setup_ns hf_ns '
                         'structure_ns quant_ns assemble_ns total_ns').split())
        for r,m,screen in split('balanced'):
            area = m['width']*m['height']
            if not screen or (area >= 512**2 and not r['key'].endswith('85')):
                continue
            out = run.run(m,r['key'],Path(tmp),trace=True,known=r['stream'])
            assert out['ok'],(r['image'],r['key'],out['log'][-350:])
            trace = json.loads(out['trace'])
            planned = list(read(out['log']))
            assert len(planned)>=trace['pixel_probes']
            for i,p in enumerate(planned):
                writer.writerow([r['image'],m['family'],r['key'][-2:],area,i,*p])
            f.flush()


if __name__=='__main__':
    run_panel(sys.argv[1])
