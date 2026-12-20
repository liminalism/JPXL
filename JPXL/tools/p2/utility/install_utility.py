"""Patch the disposable workspace only, after install_select.py."""
from pathlib import Path
import run

run.check()
src = Path('JPXL/crates/jpxl-encode-policy/src')
for name in ('decision.rs', 'parameters.rs'):
    (src / name).write_bytes(Path(name).read_bytes())
with (src / 'selective.rs').open('a') as f:
    f.write('\ninclude!("decision.rs");\n')
q = src / 'quality.rs'
s = q.read_text()
mark = '&& std::env::var_os("P2_DIST").is_some()'
assert s.count(mark) == 1
s = s.replace(mark, mark + """
            && (crate::selective::worth_collecting(self.threshold())
                || std::env::var_os("P2_PRICE").is_some())""")
i = s.index('            let change = next != rung')
j = s.index('            if change {', i)
s = s[:i] + """
            let proposed = next != rung
                && !(desired * 2.0 - l..=l).contains(&estimate);
            let change = if std::env::var_os("P2_PRICE").is_some() {
                proposed && policy.correct(estimate, step > 0.0, lo, l)
            } else {
                policy.price(self.ctx.source_area(), &x, if proposed { step } else { 0.0 })
            };
            if std::env::var_os("JPXL_QUALITY_TRACE").is_some() {
                eprintln!("select {dt} {} {}", 100.0 - estimate.exp(), if change { step } else { 0.0 });
            }
""" + s[j:]
q.write_text(s)
