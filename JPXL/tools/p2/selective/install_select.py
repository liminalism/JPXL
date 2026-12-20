"""Apply only to the disposable Colab workspace after install_post.py."""
from pathlib import Path

import run

run.check()
src = Path('JPXL/crates/jpxl-encode-policy/src')
assert (src / 'postquant.rs').is_file() and not (src / 'selective.rs').exists()

ctx = src / 'candidate.rs'
cs = ctx.read_text()
anchor = "impl<'a> CandidateSearchContext<'a> {"
assert cs.count(anchor) == 1
cs = cs.replace(anchor, anchor + """
    pub(crate) fn source_area(&self) -> u64 {
        u64::from(self.frame.width()) * u64::from(self.frame.height())
    }
""")
q = src / 'quality.rs'
s = q.read_text()
start = s.index('        let observe=self.policy_id')
end = s.index('        let (pixels, geometry, structure)', start)
s = s[:start] + """
        let policy = if self.policy_id == 0 && self.anchor.is_none() && self.probes.is_empty()
            && std::env::var_os("P2_DIST").is_some()
        {
            crate::selective::Policy::for_target(
                self.threshold(), self.budget.reserve, self.ctx.source_area(),
            )
        } else {
            None
        };
        if policy.is_some() {
            crate::postquant::start();
        }
""" + s[end:]
s = s.replace('        if observe {', '        if let Some(policy) = policy {')
start = s.index('            if std::env::var_os("P2_COLLECT")')
end = s.index('            let desired=', start)
s = s[:start] + '            let estimate = policy.estimate(&x);\n' + s[end:]
start = s.index('            let change=next!=rung')
end = s.index('            if change {', start)
s = s[:start] + """
            let lo = loss(self.threshold() + self.one_shot_band()).ln();
            let change = next != rung
                && !(desired * 2.0 - l..=l).contains(&estimate)
                && policy.correct(estimate, step > 0.0, lo, l);
            eprintln!("select {dt} {} {}", 100.0 - estimate.exp(), if change { step } else { 0.0 });
""" + s[end:]
assert 'if let Some(policy) = policy' in s and 'P2_COLLECT' not in s
for name in ('selective.rs', 'frozen.rs'):
    (src / name).write_bytes(Path(name).read_bytes())
ctx.write_text(cs)
q.write_text(s)
with (src / 'lib.rs').open('a') as f:
    f.write('\nmod selective;\n')
