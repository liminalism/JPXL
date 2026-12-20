"""Family-held-out loss calibration and absolute residual prediction."""
from pathlib import Path
import json,os
import numpy as np
import run
from capture import records

def split(e):
    rows=list(records(e+'.jsonl'))
    meta={r['name']:r for r in run.rows()}
    assert len(rows)==582 and all(meta[r['image']]['split']=='development' for r in rows)
    families=sorted({meta[r['image']]['family'] for r in rows})
    assert len(families)==96
    return [(r,meta[r['image']],meta[r['image']]['family'] in families[::4]) for r in rows
            if not r['trace'].get('routed_candidates')]

def collect(e):
    os.environ.update(P2_DIST='1',P2_COLLECT='1')
    with open('fit-'+e+'.jsonl','x') as f:
        for r,m,screen in split(e):
            if screen: continue
            args=run.cmd(m['path'],'unused.jxl',r['key'],4)
            args[0]='./pilot'
            out=run.invoke(args,4)
            assert out['rc']==0,out['log']
            dt,rung,a,b=json.loads(out['log'].split('pilot ')[-1])
            p=r['trace']['probes'][0]
            assert p['rung']==rung and len(a)==len(b)==35
            print(json.dumps(dict(family=m['family'],q=int(r['key'][-2:]),us=dt,
                                  a=a,b=b,score=p['score'])),file=f,flush=True)

def ridge(X,y,alpha):
    mean=X.mean(axis=0)
    std=np.maximum(X.std(axis=0),1e-6)
    z=(X-mean)/std
    w=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-y.mean()))/std
    return np.r_[y.mean()-mean@w,w]

def fit(e):
    data=list(records('fit-'+e+'.jsonl'))
    assert len(data)==378
    col=lambda name:np.array([r[name] for r in data])
    X,B=col('a'),col('b')
    y=np.log(np.maximum(.1,100-col('score')))
    fam=col('family')
    def predict(w,A):
        return w[0]+A@w[1:]
    oof=np.zeros(len(y))
    slopes=oof.copy()
    for family in np.unique(fam):
        test=fam==family
        w=ridge(X[~test],y[~test],6.)
        oof[test]=predict(w,X[test])
        dx=B[test,30]-X[test,30]
        slopes[test]=np.where(dx>.01,(oof[test]-predict(w,B[test]))/np.maximum(.01,dx),.9)
    beta=np.clip(slopes,.35,2.)
    Z=np.column_stack([X,oof,beta,np.log(100-col('q'))])
    # Out-of-family absolute loss residual estimates the local scale.
    sigma=ridge(Z,np.minimum(.5,abs(y-oof)),80.)
    w=ridge(X,y,6.)
    print(e,len(data),'families',len(np.unique(fam)),'pilot us',np.percentile(col('us'),[50,95]),
          'OOF log error',np.percentile(abs(y-oof),[50,90]),'beta',np.percentile(slopes,[10,50,90]),
          'spread',np.percentile(predict(sigma,Z),[10,50,90]),flush=True)
    np.savetxt('weights-'+e,np.r_[w,sigma])

if __name__=='__main__':
    run.check()
    run.PINS['pilot']=run.sha('pilot')
    for effort in ['fast','balanced']:
        if not Path('fit-'+effort+'.jsonl').exists(): collect(effort)
        fit(effort)
