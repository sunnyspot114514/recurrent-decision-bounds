"""Board-paired timing contrasts, conditional on the observed rankings."""
import sys
from pathlib import Path
import numpy as np
from sampling_score import rows

def score(folder):
    a=np.load(folder/'active.npz')
    b=np.load(folder/'sampling.npz')
    r=np.load(folder/'reference.npz')
    assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['ids'],r['ids'])
    ids=a['ids'][:,0].astype(int)-2404
    y=np.where(r['truth'][:,:,0]!=r['truth'][:,:,1],np.arange(4,10),10).min(1)
    tab=np.genfromtxt(folder/'timing.csv',delimiter=',',names=True)
    assert np.array_equal(y,tab['truth'])
    early=y<=5;late=(y>=6)&(y<=9);event=y<=9
    idx=np.random.default_rng(1107).integers(0,768,(3000,768))
    summary=[];pairs=[]
    for policy in ['fixed','natural']:
        preds={}
        for k in a.files[1:]+['early','gap']:
            t,n,m=(a[k] if k in a.files else b[k]).T
            assert np.array_equal(np.sort(n),np.arange(len(y)))
            z=np.where(n<3419,np.where(t<10,t,m),10) if policy=='fixed' else t
            preds[k]=z[None,:]
        preds['segments']=tab['segments_B' if policy=='fixed' else 'segments'][None,:]
        for tag in ['','_pool']:
            preds['random'+tag]=np.vstack([preds['random'+str(i)+tag] for i in range(8)])
        for k,z in preds.items():
            def count(m): return round(m.sum(1).mean(),4)
            hits=(z==y)&event
            if policy=='fixed':assert (np.sum(z<10,axis=1)==3419).all()
            summary.append([policy,k,len(y),event.sum(),early.sum(),late.sum(),count(z<10),count((z<10)&~event),count(hits),count(hits&early),count(hits&late),*[count(hits&(y==t)) for t in range(4,10)]])
        for k,h in [('active','random'),('active','reverse'),('active','early'),('active','gap'),('active','segments'),('active','active_pool'),('active_pool','random_pool'),('random','random_pool')]:
            delta=(preds[k]==y).mean(0)-(preds[h]==y).mean(0)
            for scope,m in [('all',event),('early',early),('late',late)]:
                num=np.bincount(ids[m],weights=delta[m],minlength=768)
                den=np.bincount(ids[m],minlength=768)
                ratio=num[idx].sum(1)/den[idx].sum(1)
                pairs.append([policy,k,h,scope,num.sum(),delta[m].mean(),*np.percentile(ratio,[2.5,97.5])])
    rows(folder/'active_scores.csv','policy,method,n,events,early,late,alerts,false_alerts,hits,early_hits,late_hits,h4,h5,h6,h7,h8,h9',summary)
    rows(folder/'active_pairs.csv','policy,method,baseline,scope,net_hits,delta,lo,hi',pairs)
if __name__=='__main__':
    for name in sys.argv[1:]:score(Path(name))
