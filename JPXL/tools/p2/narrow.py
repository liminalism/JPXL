"""Development-only Q-dependent guard and independent window ablation."""
from pathlib import Path
from screen import build_probe

build_probe()
root = Path('JPXL/crates/jpxl-encode-policy/src')
quality = root / 'quality.rs'
source = quality.read_text()
marker = 'let predicted = rung_for_scale(ln_scale(predicted).exp() * multiplier);'
assert source.count(marker) == 1
# Approximate upper tail of the P1 crossing ratios on training families.
quality.write_text(source.replace(marker, '''
    let multiplier = match std::env::var("JPXL_P2_MARGIN").as_deref() {
        Ok("balanced") => 1.17 + 0.30 * ((target-75.0)/20.0).clamp(0.0, 1.0),
        Ok("fast") => 1.47 + 0.18 * ((target-75.0)/20.0).clamp(0.0, 1.0),
        _ => multiplier,
    };
    '''+marker))
entropy = root / 'entropy.rs'
source = entropy.read_text()
assert source.count('CANDIDATE_WINDOW: usize = 16;') == 1
Path('window0.rs').write_text(source)
entropy.write_text(source.replace('CANDIDATE_WINDOW: usize = 16;', 'CANDIDATE_WINDOW: usize = 5;'))
