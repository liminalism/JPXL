"""Reuse the distortion ABBA harness with only our new binary and weights."""
from pathlib import Path

s = Path('pair_dist.py').read_text()
s = s.replace(",\n                guarded=run.sha('guarded')", "")
s = s.replace("['isolated','combined','strip']", "['post']")
s = s.replace("('pilot' if mode=='isolated' else 'guarded')", "'pilot'")
assert "guarded" not in s and "for mode in ['post']" in s
exec(compile(s, 'pair_dist.py', 'exec'))
