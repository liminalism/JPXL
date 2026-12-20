"""Apply once after install.py, route/build.py and route/guard.py."""
import run
from pathlib import Path
run.check()
root=Path('JPXL/crates')
p=root/'jpxl-perceptual/src/reference.rs'
p.write_text(p.read_text()+'\n'+Path('strip.rs').read_text())
p=p.with_name('ssimulacra2.rs')
s=p.read_text()
marker='        for (scale, rs) in reference.scales().iter().enumerate() {'
a=s.index(marker,s.index('    pub fn score('))
b=s.index('            debug_assert_eq!((w, h)',a)
s=s[:a]+'''        let fuse=reference.scale_count()>1;
        for (scale, rs) in reference.scales().iter().enumerate() {
            if scale > 0 {
                if scale>1 {
                    core::mem::swap(&mut self.prev_rgb,&mut self.cur_rgb);
                    let [r,g,b]=&self.prev_rgb;
                    downscale_planes([r,g,b],w,h,&mut self.cur_rgb,executor);
                }
                w=pyramid::half(w);
                h=pyramid::half(h);
            }
'''+s[b:]
s=s.replace('                convert_planes(src, &mut self.xyb, w, executor);','''                if scale==0 && fuse {
                    crate::reference::first_strip([candidate.r(),candidate.g(),candidate.b()],w,h,&mut self.xyb,&mut self.cur_rgb,executor);
                } else {
                    convert_planes(src, &mut self.xyb, w, executor);
                }''',1)
p.write_text(s)
p=root/'jpxl-encode-policy/src/candidate/distortion.rs'
s=p.read_text()
s=s.replace('let mut scratch=ForwardScratch::new();','''let tiles=u64::from(frame.width().div_ceil(8))*u64::from(frame.height().div_ceil(8));
        let skip=tiles.div_ceil(if thin {384} else {96});
        let mut ordinal=0_u64;
        let mut scratch=ForwardScratch::new();''')
s=s.replace('let fwd=bank.get_or_insert','''let sample=ordinal;
                    ordinal+=1;
                    if sample%skip!=0 { continue; }
                    let fwd=bank.get_or_insert''')
p.write_text(s)
p=p.parent.parent/'quality.rs'
s=p.read_text()
s=s.replace('let max_finalists = budget.exact_prices.clamp(1, 2);','''let max_finalists = if std::env::var_os("P2_DIST").is_some() && (nav.bracket().is_some() || one_shot_hit) {1}
        else {budget.exact_prices.clamp(1,2)};''',1)
s=s.replace('let (predicted,prior_beta) = if std::env::var_os("P2_DIST")','let (predicted,prior_beta,pilot_guard) = if std::env::var_os("P2_DIST")',1)
s=s.replace('} else {(predicted,prior_beta)};', '} else {(predicted,prior_beta,DEFAULT_SCORE_GUARD)};',1)
pos=s.index('let (baseline, mut stats, baseline_anchor) = solve_baseline(')
s=s[:pos]+s[pos:].replace('DEFAULT_SCORE_GUARD,','pilot_guard,',1)
assert 'pilot_guard,' in s and '&& (nav.bracket().is_some() || one_shot_hit)' in s
p.write_text(s)
p=p.with_name('retarget.rs')
s=p.read_text().replace('let step=((y0-desired+k*sigma)/slope)', '''let room=(100.0-target_score-drift).max(0.1);
    let cap=met_band(target_score+drift,budget.reserve).min(2.5);
    let aim=(k*sigma).min(-(-0.6*cap/room).max(-0.9).ln_1p());
    let step=((y0-desired+aim)/slope)''').replace('Some(slope))','Some(slope),drift)')
p.write_text(s)
