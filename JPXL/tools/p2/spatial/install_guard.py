"""Disposable guard build in a second clean copy, after the tile timings."""
from pathlib import Path
import run

run.check()
p = Path('clean13/JPXL/crates/jpxl-encode-policy/src/quality.rs')
source = p.read_text()
assert 'P2_TILE' not in source and 'P2_HIGHQ' not in source
start = source.index('    let (baseline, mut stats, baseline_anchor) = solve_baseline(')
stop = source.index('        metric_version,\n    })',start)
chunk = source[start:stop]
assert chunk.count('DEFAULT_SCORE_GUARD')==5
guard = '''    let experiment_guard = if target_score > 87.0
        && features.width.min(features.height)>112
    {
        let params=std::env::var("P2_HIGHQ").expect("external fold parameters");
        let mut coefficients=params.split(',').map(|x| x.parse::<f64>().expect("parameter"));
        let (a,b,cap)=(coefficients.next().unwrap(),coefficients.next().unwrap(),
                       coefficients.next().unwrap());
        let mp=f64::from(features.width)*f64::from(features.height)/1e6;
        let flat=f64::from(features.flat_fraction);
        ((target_score-87.)*(a+b*flat*mp.sqrt())).clamp(0.,cap)
    } else { DEFAULT_SCORE_GUARD };
'''
p.write_text(source[:start]+guard+chunk.replace('DEFAULT_SCORE_GUARD','experiment_guard')+source[stop:])
