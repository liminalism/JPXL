"""Refine the disposable route arm after the generous cutoff experiment."""
import os
from pathlib import Path

assert Path.cwd()==Path('/content') and 'COLAB_RELEASE_TAG' in os.environ
path=Path('JPXL/crates/jpxl/src/lib.rs')
s=path.read_text()
a=s.index('        if try_first {')
b=s.index('                let bytes = self.finish(winner.codestream, bits);',a)
s=s[:a]+'''        let mut first = if try_first {
            self.text_candidate_competition(source,target.minimum_score,None,&mut evaluator)
        } else {
            None
        };
        // An exact escape after colour reduction failed can be much
        // larger than VarDCT. Keep the completed competition for pricing.
        if first.as_ref().and_then(|c| c.winner.as_ref()).is_some_and(|w|
            w.score < 100.0 || content_hint.unique_colours <= 64) {
            if let Some(TextCompetition {winner:Some(winner),attempts_json}) = first.take() {
'''+s[b:]
s=s.replace('            eprintln!("route-fallback");','')
marker='self.text_candidate_competition(source, target.minimum_score, byte_cap, &mut evaluator)'
assert s.count(marker)==1
s=s.replace(marker,'''if try_first {
                first
            } else {
                '''+marker+'''
            }''')
path.write_text(s)
