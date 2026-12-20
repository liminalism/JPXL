"""Install on a disposable P1 plus guide workspace in high-memory Colab."""
from pathlib import Path
import run

run.check()
src=Path('JPXL/crates/jpxl-encode-policy/src')
mod=src/'candidate'
mod.mkdir(exist_ok=True)
(mod/'distortion.rs').write_bytes(Path('distortion.rs').read_bytes())
ctx=src/'candidate.rs'
if 'mod distortion;' not in ctx.read_text():
    ctx.write_text(ctx.read_text()+'\nmod distortion;\n')
q=src/'quality.rs'
orig=Path('original_quality.rs')
if not orig.exists():
    orig.write_bytes(q.read_bytes())
s=orig.read_text()
mark='    let (baseline, mut stats, baseline_anchor) = solve_baseline('
assert s.count(mark)==1
s=s.replace(mark,'''    let (predicted,prior_beta) = if std::env::var_os("P2_DIST").is_some() {
        let start=Instant::now();
        let other=rung_for_scale((ln_scale(predicted)+0.25).exp());
        let [mut a,mut b]=ctx.distortion_pair([predicted,other])?;
        for (v,r) in [(&mut a,predicted),(&mut b,other)] {
            v.extend([ln_scale(r),f64::from(features.flat_fraction),
                (f64::from(features.width)*f64::from(features.height)).ln(),
                f64::from(base_request.restoration.epf_iters),
                if base_request.restoration.gaborish {1.0} else {0.0}]);
        }
        let dt=start.elapsed().as_micros();
        if std::env::var_os("P2_COLLECT").is_some() {
            println!("pilot [{dt}, {},{a:?},{b:?}]",predicted.get());
            std::process::exit(0);
        }
        include!("retarget.rs")
    } else {(predicted,prior_beta)};
'''+mark)
q.write_text(s)
(src/'retarget.rs').write_bytes(Path('retarget.rs').read_bytes())
