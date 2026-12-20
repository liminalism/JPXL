"""Join predictions to original P1 scores, including unchanged-stream checks."""
import csv
import numpy as np
import run
from train import split

run.check()
rows = list(csv.DictReader(open('post.csv')))
assert len(rows) == 276
with open('audit.csv','x') as f:
    writer = csv.writer(f,lineterminator='\n')
    writer.writerow('effort rerungs plans_min unchanged_identical mae_p50 mae_p90 base_hit_lost new_hit worst_image worst_q worst_delta worst_size_ratio'.split())
    for e in ('fast','balanced'):
        original = {(r['image'],r['key'][-2:]): r['stream'] for r,_,test in split(e) if test}
        items = [r for r in rows if r['effort']==e]
        assert len(items)==len(original)==138
        unchanged = [r for r in items if float(r['step'])==0]
        for r in unchanged:
            assert original[r['image'],r['q']]==r['sha'],r
        error = [abs(float(r['sigma'])-float(r['base_first'])) for r in items]
        lost = sum(r['base_one']=='1' and r['one']=='0' for r in items)
        gained = sum(r['base_one']=='0' and r['one']=='1' for r in items)
        worst = min(items,key=lambda r:float(r['score'])-float(r['base_score']))
        extra = len(items)-len(unchanged)
        result = [e,extra,extra+sum(int(r['full']) for r in items),len(unchanged),
                  *np.percentile(error,[50,90]),lost,gained,worst['image'],worst['q'],
                  float(worst['score'])-float(worst['base_score']),
                  max(int(r['size'])/int(r['base_size']) for r in items)]
        writer.writerow(result)
        print(*result)
