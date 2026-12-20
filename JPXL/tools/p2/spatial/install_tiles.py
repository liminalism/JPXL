"""Graft into a disposable copy. Reuse the existing transform and filter bodies."""
from pathlib import Path
import run

run.check()
base = Path('JPXL/crates')
snap = Path('snap13')
snap.mkdir(exist_ok=True)


def source(crate, name):
    path = base/('jpxl-'+crate)/name
    raw = snap/(crate+'-'+name.replace('/','-'))
    if not raw.exists():
        raw.write_bytes(path.read_bytes())
    return path,raw.read_text()


def rust(stem):
    return '\n'+Path(stem+'.rs').read_text()+'\n'


def part(text, start, end):
    pos = text.index(start)
    return text[pos:text.index(end,pos)]


def splice(s, a, b):
    assert s.count(a)==1, a
    return s.replace(a,b)


p,s = source('encode','src/vardct/mod.rs')
p.write_text(s+rust('tile'))
p,s = source('plan-render','tests/parity.rs')
p.write_text(s+rust('parity'))
p,s = source('plan-render','src/lib.rs')
inner = s[s.index('    fn render_inner('):]
render = rust('render')
kernel = part(inner,'let blocks = ir.lf.blocks();','// Render varblocks in bounded')
kernel = kernel.replace('for vb in group.blocks.iter() {',
                        'for &vbi in &active { let vb=&group.blocks[vbi];')
lf = part(kernel,'let idx = usize::try_from(', 'let transform = vb.transform;')
kernel = kernel.replace(lf, '''let x = rect.x0/8+bx-l;
                        let y = rect.y0/8+by-t;
                        lf[c][(y*w+x) as usize]
                    };
                    ''')
for tag,body in [
    ('LF_MUL',part(inner,'let global_scale = spatial','// Pre-compute I.5.2')),
    ('CUSTOM',part(inner,'let mut custom_cache:',"// The chunk's varblock slots")),
    ('IDCT',kernel),
    ('RESTORE',part(inner,'let restoration = spatial','// Annex K')+
               part(inner,'// Annex L: XYB','timings.colour_ms =')),
]:
    render = splice(render,'// INSERT_'+tag,body)
p.write_text(s+render)
p,s = source('perceptual','src/evaluator.rs')
key = "impl PerceptualEvaluator for PlanRenderEvaluator<'_> {"
p.write_text(splice(s,key,key+rust('evaluate'))+rust('metric'))
p,s = source('encode-policy','src/quality.rs')
key = 'pub trait PerceptualEvaluator {'
s = splice(s,key,key+'''
    fn tile_score13(&mut self, _: &jpxl_encode::vardct::PixelPlan,
        _: &[jpxl_encode::vardct::Tile13], _: Option<&ValidatedPixelPlan>) -> f64 {
        panic!("pilot needs a plan-render evaluator")
    }
''')
if Path('start.rs').exists():
    entry = '    let use_surrogates = use_surrogates && evaluator.supports_surrogate();'
    s = splice(s,entry,'''
    let mut budget=budget;
    if std::env::var_os("P2_FIXED").is_some() {
        budget.structural_builds=1;
    }
''' + entry)
    marker = '        let score_start = Instant::now();'
    assert s.count(marker)==3
    s = s.replace(marker,rust('start')+marker,1)
    ctx,old = source('encode-policy','src/candidate.rs')
    ctx.write_text(old+rust('select'))
p.write_text(s)
