"""Install the fitting-only counterfactuals after install_post.py in Colab."""
from pathlib import Path
import run

run.check()
src = Path('JPXL/crates/jpxl-encode-policy/src/quality.rs')
s = src.read_text()
start = s.index('            let w:Vec<f64>=')
end = s.index('            let desired=', start)
s = s[:start] + """
            // Hold both actions at the same leave-family-out estimate.
            let estimate = std::env::var("P2_LOG_LOSS").unwrap().parse::<f64>().unwrap();
            std::hint::black_box(&x);
""" + s[end:]
assert s.count("if change {\n                assert!(self.anchor") == 1
s = s.replace("if change {\n                assert!(self.anchor",
              'if change && std::env::var_os("P2_FORCE").is_some() {\n                assert!(self.anchor')
src.write_text(s)
