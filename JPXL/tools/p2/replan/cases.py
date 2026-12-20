"""Common setup for the Balanced replan experiment in high-memory Colab."""
import os

import run
from train import split

P1 = '812820974f797c09adf09645e4a6f7c0e1c8df52d978af492f3cc1fcf83061af'
CURSOR = '7949fa2a167cd00e5887026a4cc99f7335c4fa6cfc7ec4a075b2525a8447472e'
SMALL = 512**2
original = run.cmd


def configure():
    run.check()
    assert not any(k.startswith(('JPXL_', 'P2_')) for k in os.environ)
    run.PINS.update(cursor=CURSOR, p1=P1, optimized=run.sha('optimized'))


def encode(binary, meta, key, directory, **kw):
    def cmd(*args):
        command = original(*args)
        command[0] = './'+binary
        return command

    run.cmd = cmd
    result = run.run(meta, key, directory, **kw)
    assert result['ok'], (binary,meta['name'],key,result['log'][-450:])
    return result


def panel():
    for r,m,screen in split('balanced'):
        area = m['width'] * m['height']
        yield r,m,screen,area,int(r['key'].split('-')[-1])
