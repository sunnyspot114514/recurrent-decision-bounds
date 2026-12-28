"""Score locked ranks. Average counts across three assignments, never votes."""
from pathlib import Path
import csv
import numpy as np

def rows(path,head,items):
    with open(path,'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(head.split(','))
        w.writerows(items)

def score(folder):
    new=np.load(folder/'sampling.npz')
    ref=np.load(folder/'reference.npz')
    assert np.array_equal(new['ids'],ref['ids'])
    old=np.genfromtxt(folder/'timing.csv',delimiter=',',names=True)
    y=old['truth']
    assert np.array_equal(np.column_stack([old[k] for k in old.dtype.names[:4]]),new['ids'])
    assert np.array_equal(y,np.where(ref['truth'][:,:,0]!=ref['truth'][:,:,1],np.arange(4,10),10).min(1))
    active=y<10;late=active&(y>=6)
    ids=new['ids'][:,0].astype(int)-2404
    idx=np.random.default_rng(9017).integers(0,768,(3000,768))
    summary=[];diffs=[]
    for policy in ['natural','fixed']:
        pred={}
        for k in new.files[1:]:
            first,rank,best=new[k].T
            assert np.array_equal(np.sort(rank),np.arange(len(y)))
            z=first if policy=='natural' else np.where(rank<3419,np.where(first<10,first,best),10)
            pred[k]=z[None,:]
        suffix='_B' if policy=='fixed' else ''
        assert np.array_equal(pred['early'][0],old['secant64'+suffix])
        pred['segments']=old['segments'+suffix][None,:]
        for kind in ('near','far'):
            for tag in ('','_three'):
                pred[kind+tag]=np.vstack([pred[kind+str(k)+tag] for k in range(3)])
        for k,z in pred.items():
            def count(m): return round(m.sum(1).mean(),3)
            hit=(z==y)&active
            summary.append([policy,k,len(y),active.sum(),late.sum(),count(z<10),count((z<10)&~active),count(hit),count(hit&late),*[count(hit&(y==i)) for i in range(4,10)]])
        for a,b in [('gap','early'),('ends','early'),('late','early'),('near','early'),('far','near'),('far_three','near_three'),('near_three','near'),('far_three','far'),('far_three','early'),('far_three','segments')]:
            d=(pred[a]==y).mean(0)-(pred[b]==y).mean(0)
            for scope,m in [('all',active),('late',late)]:
                n=np.bincount(ids[m],weights=d[m],minlength=768)
                den=np.bincount(ids[m],minlength=768)
                dist=n[idx].sum(1)/den[idx].sum(1)
                diffs.append([policy,a,b,scope,round(n.sum(),3),d[m].mean(),*np.percentile(dist,[2.5,97.5])])
    rows(folder/'sampling_scores.csv','policy,method,n,events,late,alerts,false_alerts,hits,late_hits,h4,h5,h6,h7,h8,h9',summary)
    rows(folder/'sampling_pairs.csv','policy,method,baseline,scope,net_hits,delta,lo,hi',diffs)
if __name__=='__main__':
    import sys
    for folder in sys.argv[1:]: score(Path(folder))
