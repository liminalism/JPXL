"""Instrument only a disposable high-memory Colab P1 extraction."""
import os
import json
from pathlib import Path

assert Path.cwd()==Path('/content') and 'COLAB_RELEASE_TAG' in os.environ
crates=Path('JPXL/crates')
render=crates/'jpxl-plan-render/src/lib.rs'
policy=crates/'jpxl-encode-policy/src/quality.rs'
s=render.read_text()
start=s.index('        let guide: Vec<(u32, u32)> = (0..buckets)')
end=s.index('        let direct = guide',start)
s=s[:start]+'''        // Bucket endpoints are monotone. Carry the threshold cursor
        // across both ends and into the following bucket.
        let mut level = 0;
        let mut advance = |bits| {
            let x = f32::from_bits(bits);
            while thresholds.get(level).is_some_and(|&t| t <= x) {
                level += 1;
            }
            u32::try_from(level).unwrap_or(u32::MAX)
        };
        let guide: Vec<(u32, u32)> = (0..buckets)
            .map(|b| {
                let lo = u32::try_from(b).unwrap_or(0) << shift;
                let hi = lo + ((1u32 << shift) - 1);
                (advance(lo), advance(hi))
            })
            .collect();
'''+s[end:]
render.write_text(s.replace('#[inline]\nfn level_of(', '#[cfg(test)]\n#[inline]\nfn level_of('))
s=policy.read_text()
model=json.loads(Path('model.json').read_text())
marker='    let (baseline, mut stats, baseline_anchor) = solve_baseline('
assert s.count(marker)==1 and s.count('nav.in_band(0)')==1
s=s.replace(marker,'''    let predicted = if let (Some(a),Ok(offset)) =
        (transform_features.as_ref(), std::env::var("P2_OFFSET")) {
        let weights: [f64;10] = if preset == RateSearchPreset::Fast { FAST } else { BALANCED };
        let fv = [
            1.0,(15.0/(100.0-target_score).max(0.1)).ln(),
            (f64::from(features.width)*f64::from(features.height)/100000.0).ln(),
            a.ln_ac_y_mean+4.0,(0.001+a.chroma_ac_ratio).ln(),
            (0.01+a.high_low_ratio).ln(), a.near_zero_frac_1e3,
            f64::from(features.flat_fraction), a.directional_asymmetry,
            a.ln_ac_y_q90-a.ln_ac_y_q50,
        ];
        let correction = weights.iter().zip(fv).map(|(w,x)| w*x).sum::<f64>();
        let reserve = offset.parse::<f64>().unwrap_or(0.0)
            + 0.10*((target_score-85.0)/10.0).clamp(0.0,1.0);
        let shift = if confident_stop { correction.clamp(-0.25,0.25) + reserve }
                    else { reserve };
        rung_for_scale((ln_scale(predicted)+shift).exp())
    } else { predicted };
'''.replace('FAST',str(model['fast']['weights'])).replace('BALANCED',str(model['balanced']['weights']))+marker)
s=s.replace('nav.in_band(0)','''nav.in_band(0) || (std::env::var_os("P2_OFFSET").is_some()
            && nav.probes.first().is_some_and(|p| p.feasible))''')
policy.write_text(s)
