"""Remove one kind of reuse at a time in a disposable P1 extraction."""
from pathlib import Path
import run

run.check()
path = Path('JPXL/crates/jpxl-perceptual/src/evaluator.rs')
src = path.read_text()
assert 'JPXL_P2' not in src
Path('evaluator0.rs').write_text(src)
src = src.replace('ReferenceRetention::default_for(width, height),', '''
            if std::env::var_os("JPXL_P2_REBLUR").is_some() {
                ReferenceRetention::PlanesOnly
            } else {
                ReferenceRetention::default_for(width, height)
            },''')
src = src.replace('return Ok((observation, Some(candidate)));', '''
            let retain = std::env::var_os("JPXL_P2_REPLAN").is_none();
            return Ok((observation, retain.then_some(candidate)));''')
assert src.count('JPXL_P2_') == 2
path.write_text(src)
