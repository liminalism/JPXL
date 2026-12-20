"""Separate misses on either side of the first-probe acceptance interval."""
import csv
import numpy as np
import run

run.check()
with open('landings.csv','w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow(['mode','effort','q','n','below_guard','one','above_or_retried','rescues','mean_score_delta',
                     'worst_score_image','worst_delta','worst_size_image','max_size_ratio'])
    for mode in ['isolated','combined']:
        data=list(csv.DictReader(open(mode+'.csv')))
        for effort in ['fast','balanced']:
            for q in [0,*run.Q]:
                g=[r for r in data if r['effort']==effort and (q==0 or int(r['q'])==q)]
                below=sum(float(r['first'])<float(r['q'])+(float(r['drift']) if mode=='combined' else 0) for r in g)
                one=sum(int(r['one']) for r in g)
                deltas=[float(r['score'])-float(r['base_score']) for r in g]
                ratios=[int(r['size'])/int(r['base_size']) for r in g]
                out=[mode,effort,q or 'all',len(g),below,one,len(g)-below-one,sum(int(r['rescue']) for r in g),
                     np.mean(deltas),g[np.argmin(deltas)]['image'],min(deltas),g[np.argmax(ratios)]['image'],max(ratios)]
                writer.writerow(out)
                if not q: print(out)
