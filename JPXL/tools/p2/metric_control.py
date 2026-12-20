"""Controlled calibration on synthetic pairs. Never modify the checkout."""
import csv
from pathlib import Path
import subprocess as sp
import tempfile

import numpy as np
import run


def measure():
    run.check()
    with tempfile.TemporaryDirectory(dir='.') as td:
        tmp = Path(td)
        sp.run(['tar','xzf','src.tar.gz','-C',tmp], check=True)
        root = tmp/'JPXL'
        crate = root/'crates/jpxl-perceptual'
        example = crate/'examples/metric_control.rs'
        example.parent.mkdir(exist_ok=True)
        example.write_bytes(Path('metric_control.rs').read_bytes())
        blur = crate/'src/blur.rs'
        ref = crate/'src/reference.rs'
        original = blur.read_text()
        original_ref = ref.read_text()
        for binary in ['direct', 'f32', 'extra', 'stride']:
            if binary == 'f32':
                blur.write_text(original.replace('f64', 'f32'))
            if binary == 'extra':
                blur.write_text(original)
                # Stress only the small-image stop rule in a disposable copy.
                old = ref.read_text()
                stop = 'if w < MIN_DIMENSION as usize || h < MIN_DIMENSION as usize {'
                assert old.count(stop) == 1
                ref.write_text(old.replace(stop, 'if w < 2 || h < 2 {'))
            if binary == 'stride':
                ref.write_text(original_ref)
                score = crate/'src/ssimulacra2.rs'
                old = score.read_text()
                assert 'c * crate::SCALES * 6' in old
                score.write_text(old.replace('c * crate::SCALES * 6', 'c * scales.len() * 6'))
            sp.run(['cargo','build','--release','--locked','-p','jpxl-perceptual',
                    '--features','evaluator','--example','metric_control'], cwd=root,check=True)
            sp.run(['cp', root/'target/release/examples/metric_control',tmp/binary],check=True)
        with open('calibration.csv','w') as log:
            writer = csv.writer(log,lineterminator='\n')
            writer.writerow(['content','width','height','independent','internal','direct',
                             'conversion','round16','blur32','extra_scale','short_stride'])
            for w,h in [(256,80),(256,112),(256,113),(256,128),(256,192),(512,384),(1024,768)]:
                y,x,c = np.indices((h,w,3))
                for mode in (('flat','texture','art') if h==80 else ('flat','texture')):
                    a = 45 + 59*c + (x>w//2)*21
                    if mode=='texture':
                        a += ((x*13+y*29+5*c)%37)-18
                    b = a + ((x//7+y//9)%3)-1
                    if mode == 'art':
                        import cv2
                        row = next(r for r in run.rows() if r['name']=='art_13_ac4be6ee')
                        assert row['split']=='development' and run.sha(row['path'])==row['sha256']
                        out = tmp/'sample.jxl'
                        assert not run.invoke(run.cmd(row['path'],out,'q-balanced-85',4),4)['rc']
                        run.decode(out,tmp/'dj.ppm',False)
                        a = cv2.imread(row['path'])[:,:,::-1]
                        b = cv2.imread(str(tmp/'dj.ppm'))[:,:,::-1]
                    for pixels,name in [(a,'a'),(b,'b')]:
                        raw = pixels.astype('uint8').tobytes()
                        (tmp/name).write_bytes(raw)
                        (tmp/(name+'.ppm')).write_bytes(f'P6\n{w} {h}\n255\n'.encode()+raw)
                    scores = run.score(tmp/'a.ppm',tmp/'b.ppm')
                    def probe(name):
                        output = sp.check_output([tmp/name,str(w),str(h),tmp/'a',tmp/'b'],text=True)
                        return [float(line.split()[1]) for line in output.splitlines()]
                    writer.writerow([mode,w,h,scores['ssimulacra2'],scores['ssimulacra2_jpxl'],
                                     *probe('direct'),probe('f32')[0],probe('extra')[0],probe('stride')[0]])


if __name__ == '__main__':
    measure()
