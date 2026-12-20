"""Insert diagnostic timestamps in a disposable Colab checkout only."""
from pathlib import Path
import run

run.check()
lib = Path('JPXL/crates/jpxl-encode-policy/src/lib.rs')
s = lib.read_text()
assert 'replan_start' not in s


def before(marker, code, begin=0):
    global s
    i = s.index(marker, begin)
    s = s[:i] + code + '\n' + s[i:]


before('    let (pixels, geometry) = build_pixel_plan(',
       '    let replan_start = std::time::Instant::now();')
ret = '    Ok((jpxl_encode::vardct::validate_pixels(pixels)?, geometry))'
assert s.count(ret)==1
s = s.replace(ret, """
    let pixels = jpxl_encode::vardct::validate_pixels(pixels)?;
    eprintln!("rp_total {}", replan_start.elapsed().as_nanos());
    Ok((pixels, geometry))""")
hf = ('    let tables = quant_workspace.hf_tables(' if 'quant_workspace.hf_tables(' in s
      else '    let hf_quants = HfQuantizers::new_with_scales_and_matrices(')
for mark, name in [
    ('    let decision = FrameDecision {', 'start'),
    (hf, 'tables'),
    ('    let prealloc_families = if cover_mode', 'structure'),
    ('    let quantized_groups =', 'quant'),
    ('    let mut lf_groups = Vec::new();', 'assemble'),
]:
    before(mark, f'    let rp_{name} = std::time::Instant::now();', s.index('fn build_pixel_plan('))
before('    Ok((pixel_plan, geometry))', """
    let rp_end = std::time::Instant::now();
    eprintln!("rp_phases {} {} {} {} {} {} {} {}",
        u8::from(!matches!(reuse, AnchorReuse::None)),
        hf_quants.by_key.len(), quantizer_transforms.len(),
        (rp_tables-rp_start).as_nanos(), (rp_structure-rp_tables).as_nanos(),
        (rp_quant-rp_structure).as_nanos(), (rp_assemble-rp_quant).as_nanos(),
        (rp_end-rp_assemble).as_nanos());
""")
lib.write_text(s)
