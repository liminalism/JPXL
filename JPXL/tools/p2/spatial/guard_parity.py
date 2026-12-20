"""Require actual guard binary parity below the ramp, with no guard parameters."""
from tempfile import TemporaryDirectory
from spatial import Path, configure, joined, key, records, run, write


def low_targets(tmp):
    for (src,m,e,q),prior in joined():
        if q>87:
            continue
        path=tmp/'unchanged.jxl'
        path.unlink(missing_ok=True)
        assert run.sha(Path(m['path']))==m['sha256']
        cmd=run.cmd(Path(m['path']),path,src['key'],4)
        cmd[0]='./guard'
        health=run.health()
        assert not health['swap'] and health['available']>=8*2**30
        out=run.invoke(cmd,4)
        assert out['rc']==0 and run.sha(path)==prior['prod'],(src['image'],e,q)
        yield dict(image=src['image'],effort=e,q=q,sha=run.sha(path))


if __name__=='__main__':
    configure()
    run.PINS['guard']=Path('guard.sha').read_text().split()[0]
    run.check()
    result=Path('guard_parity.csv')
    if not result.exists():
        with TemporaryDirectory(dir='.') as d:
            write(result,list(low_targets(Path(d))))
    expected={key(r):r['sha'] for r in records('sweep.csv')
              if r['arm']=='production' and int(r['q'])<=87}
    rows=records(result)
    assert len(rows)==len(expected)==504
    assert {key(r):r['sha'] for r in rows}==expected
    print('guard byte parity',len(rows))
