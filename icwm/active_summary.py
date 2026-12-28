"""Combined paired resampling, stratified by test split. Rankings held fixed."""
from pathlib import Path
from sampling_score import rows
import numpy as np

def fixed(x):
    t,r,m=x.T
    return np.where(r<3419,np.where(t<10,t,m),10)
parts=[]
for split in ('replay','fresh','confirm','holdout'):
    root=Path(split)
    new=np.load(root/'active.npz')
    base=np.load(root/'sampling.npz')
    tab=np.genfromtxt(root/'timing.csv',delimiter=',',names=True)
    y=tab['truth']
    assert np.array_equal(new['ids'],np.column_stack([tab[k] for k in tab.dtype.names[:4]]))
    ids=tab['board'].astype(int)-2404
    assert (root/'allocation.csv').read_bytes()==Path('replay/allocation.csv').read_bytes()
    z={k:fixed(new[k])[None,:] for k in ('active','reverse','active_pool')}
    z['random']=np.stack([fixed(new['random'+str(i)]) for i in range(8)])
    for k in ('early','gap'):z[k]=fixed(base[k])[None,:]
    z['segments']=tab['segments_B'][None,:]
    out=[]
    for scope,mask in [('all',y<10),('early',y<=5),('late',(y>=6)&(y<=9))]:
        hits={k:(v==y).mean(0) for k,v in z.items()}
        for k,h in hits.items():
            if k=='active':continue
            out.append((scope,k,np.bincount(ids[mask],weights=(hits['active']-h)[mask],minlength=768),
                        np.bincount(ids[mask],minlength=768)))
    parts.append(out)
rng=np.random.default_rng(417)
# Same board indices for every contrast within a split.
samples=[rng.integers(768,size=(3000,768)) for _ in parts]
result=[]
for contrasts in zip(*parts):
    scope,k=contrasts[0][:2]
    assert all(c[:2]==(scope,k) for c in contrasts)
    n,d=[sum(c[j][ix].sum(1) for c,ix in zip(contrasts,samples)) for j in [2,3]]
    diff,total=[sum(c[j].sum() for c in contrasts) for j in [2,3]]
    result.append([scope,k,total,diff,diff/total,*np.percentile(n/d,[2.5,97.5])])
rows('active_summary.csv','scope,baseline,events,net_hits,delta,lo,hi',result)
