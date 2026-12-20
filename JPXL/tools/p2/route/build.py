"""Apply experimental arms only to a disposable Colab P1 extraction."""
from pathlib import Path
import os

assert Path.cwd()==Path('/content') and 'COLAB_RELEASE_TAG' in os.environ
root=Path('JPXL/crates')
def change(s,a,b,n=1):
    assert s.count(a)==n,a
    return s.replace(a,b,1)

ent=root/'jpxl-encode-policy/src/entropy.rs'
s=ent.read_text()
assert s==Path('entropy.rs').read_text()
s=change(s,'struct Cluster {','struct Cluster {\n    cache: Option<Vec<PriceCounts>>,')
s=change(s,'clusters.push(Cluster {','clusters.push(Cluster {\n            cache: prepare_counts(&values, candidates),')
s=change(s,'ca.values = merged;','ca.cache = prepare_counts(&merged, candidates);\n            ca.values = merged;',2)
s=change(s,'''let merged = merge_values(&ca.values, &cb.values);
        let (merged_cost, _) = best_config_with(&merged, candidates);''','let merged_cost = price_edge(ca,cb,candidates);')
s=change(s,'''let merged = merge_values(&ca.values, &cb.values);
        Some(best_config_with(&merged, candidates).0)''','Some(price_edge(ca,cb,candidates))')
ent.write_text(s+'\n'+Path('tokens.rs').read_text())

lib=root/'jpxl/src/lib.rs'
s=lib.read_text()
Path('lib3.orig').write_text(s)
marker='let frame = jpxl_encode_policy::preprocess_frame_owned(raw_frame, &request)?;\n        let mut evaluator = evaluator.with_metric(target.metric);'
s=change(s,marker,r'''let mut evaluator = evaluator.with_metric(target.metric);
        let try_first = std::env::var_os("P2_ROUTE").is_some() && self.text_routing
            && content_hint.class == jpxl_encode_policy::content_class::ContentClass::TextUiLineArt
            && content_hint.unique_colours <= 3072 && target.minimum_score >= 75.0;
        if try_first {
            if let Some(TextCompetition {winner:Some(winner),attempts_json}) =
                self.text_candidate_competition(source,target.minimum_score,None,&mut evaluator) {
                let bytes = self.finish(winner.codestream, bits);
                let trace_json = Some(format!("{{\"routed_candidates\":{attempts_json},\"early\":true,\"achieved_score\":{}}}",winner.score));
                let report = PerceptualOutcome {
                    requested_score: target.minimum_score,
                    achieved_score: Some(winner.score),
                    exact_bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                    metric_version: target.metric.version(),
                    status: PerceptualStatus::Met,
                    probes: 0,
                    prices: 0,
                    saturated: false,
                    trace_json,
                };
                return Ok((bytes, EncodeReport::Perceptual(report)));
            }
            eprintln!("route-fallback");
        }
        let frame = jpxl_encode_policy::preprocess_frame_owned(raw_frame, &request)?;''')
lib.write_text(s)
