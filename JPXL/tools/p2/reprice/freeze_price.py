"""Reprice the frozen Balanced pilot without looking at screen outcomes."""
import json
from pathlib import Path

import run
from calibrate import arm, rust
from matched_functions import save
from outcomes import fitting, records

run.check()
assert run.sha('old/gate.json') == '7a69d78ed7060d1ba19caea6112c8f2d75ddd1e60c9d21c6e3445b56002c7e3e'
assert run.sha('old/outcomes-balanced.jsonl') == 'f05e0968340f84a94f1d15b023367c5765f2186bff0dbe3b820b5c790fb52bde'
models = json.loads(Path('old/gate.json').read_text())
cases = fitting('balanced')[0]
outcomes = list(records('old/outcomes-balanced.jsonl'))
assert len(outcomes) == len(cases) == 378
assert all(r['stream'] == o['base'] for (r, _), o in zip(cases, outcomes))
audit = []
for q in run.Q:
    pooled = models['balanced']['bands'][str(q)]['sides']
    for large in (False, True):
        panel = [(r, o) for (r, m), o in zip(cases, outcomes)
                 if r['trace']['requested_score'] == q
                 and (m['width'] * m['height'] >= 512**2) == large]
        assert len(panel) == (7 if large else 56)
        for i, label in enumerate(('coarser', 'finer')):
            side = arm(panel, bool(i))
            assert not side['safe'] if large else side['safe'] == pooled[i]['safe']
            audit.append(dict(q=q, large=int(large), direction=label,
                              pooled_after=pooled[i]['after'], **side))
save('support9.csv', audit)
# A share of 1 disables collection even for a certain miss. No large
# direction has twelve examples. Fast is an unchanged negative control.
for e, model in models.items():
    model['costs'] = [dict(share=.128 if e == 'balanced' else 1.), dict(share=1.)]
Path('gate.json').write_text(json.dumps(models, allow_nan=False))
Path('frozen.rs').write_text('\n'.join(rust(e, m) for e, m in models.items()))
print(run.sha('gate.json'), run.sha('frozen.rs'))
