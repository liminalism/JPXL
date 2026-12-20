"""Patch only a disposable Colab workspace. Do not install in production."""
from pathlib import Path
import run

run.check()
src = Path('JPXL/crates/jpxl-encode-policy/src')
q = src / 'quality.rs'
lib = src / 'lib.rs'
s = q.read_text()
assert 'P2_OFFSET' not in s
marker = '    let use_surrogates = use_surrogates && evaluator.supports_surrogate();'
assert s.count(marker) == 1
s = s.replace(marker, """
    // Disallow a fresh finalist on every fixed arm, including zero.
    let mut budget = budget;
    if std::env::var_os("P2_OFFSET").is_some() {
        budget.structural_builds = 1;
    }
""" + marker)
marker = '        let score_start = Instant::now();'
assert s.count(marker) == 3
s = s.replace(marker, """
        if fresh && self.policy_id == 0 && self.probes.is_empty()
            && let Ok(offset) = std::env::var("P2_OFFSET")
        {
            assert_eq!(self.anchor_rung, Some(rung));
            assert!(self.anchor.is_some() && self.anchor_reuse_cfl);
            let first = neighbor(rung, &offset);
            if first != rung {
                drop(pixels);
                return self.probe(first, false);
            }
        }
""" + marker, 1)
q.write_text(s + '\n' + Path('neighbor.rs').read_text() + '\n')
s = lib.read_text()
marker = '    if let Some(slot) = capture {'
assert s.count(marker) == 1
s = s.replace(marker, """
    if std::env::var_os("JPXL_QUALITY_TRACE").is_some() {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut cover = DefaultHasher::new();
        for (_, _, rect, blocks) in &groups {
            (rect.x0, rect.y0, blocks.len()).hash(&mut cover);
            for b in blocks.iter() {
                (b.origin.bx(), b.origin.by(), b.transform.dct_select()).hash(&mut cover);
            }
        }
        let mut factors = DefaultHasher::new();
        format!("{:?}{:?}", cfl.correlation, cfl.groups).hash(&mut factors);
        let mode = match reuse {
            AnchorReuse::None => "fresh",
            AnchorReuse::CoverOnly(_) => "cover",
            AnchorReuse::CoverAndCfl(a) => {
                assert!(Arc::ptr_eq(&a.cfl, &cfl));
                "both"
            }
        };
        eprintln!("structure11 {mode} {:016x} {:016x}", cover.finish(), factors.finish());
    }
""" + marker)
lib.write_text(s)
