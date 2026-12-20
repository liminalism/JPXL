"""Apply after copying neighbors/ to a throwaway high-memory runtime."""
from pathlib import Path
import runpy

path = Path('JPXL/crates/jpxl-encode-policy/src/quality.rs')
assert 'P2_OFFSET' not in path.read_text()
runpy.run_path('install_neighbors.py')
source = path.read_text()


def splice(marker, replacement):
    global source
    assert source.count(marker) == 1, marker
    source = source.replace(marker, replacement)


splice('"zero" => rung,', '''"zero" => rung,
        s if s.starts_with("exact=") || s.starts_with("wide=") =>
            Rung::new(s.split_once('=').unwrap().1.parse().unwrap()),''')
splice('self.band().min(2.5)', '''if std::env::var("P2_OFFSET").is_ok_and(|v| v.starts_with("wide=")) {
            self.band()
        } else {
            self.band().min(2.5)
        }''')
marker = 'let chosen = finalists.swap_remove(pick);'
splice(marker, marker + '\n' + Path('observe.rs').read_text())
path.write_text(source)
