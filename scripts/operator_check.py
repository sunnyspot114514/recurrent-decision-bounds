"""Audit signs, direct crossings, and winner changes missed at the endpoint."""
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results/operator'
p=np.loadtxt(root/'predictions.csv',delimiter=',',skiprows=1)
a=np.loadtxt(root/'diagnostics.csv',delimiter=',',skiprows=1)
assert np.array_equal(p[:,:4],a[:,:4])
assert np.array_equal(p[:,4],np.where(a[:,7:]>1,np.arange(4,10),10).min(1))
e=np.loadtxt(root/'eligibility.csv',delimiter=',')
z=np.loadtxt(root/'test.csv',delimiter=',').reshape(-1,6,12,7).transpose(0,2,1,3).reshape(-1,6,7)
z=z[e[:,5]==e[:,6]]
assert (z[:,:,:4]==p[:,None,:4]).all()
flags=z[:,:,5]!=z[:,:,6]
actual=np.where(flags,np.arange(4,10),10).min(1)
for ids in [np.ones(len(a),bool),a[:,1]==0]:
    change=ids&(actual!=10)
    print('N, events, recovered, clean winner changes by event, median residual',
          sum(ids),sum(change),sum(change&~flags[:,5]),
          sum(z[np.where(change)[0],actual[change].astype(int)-4,5]!=e[e[:,5]==e[:,6]][change,5]),
          np.median(a[ids,6]))
    print('direct flags, true flags, exact hits',sum(ids&(p[:,4]!=10)),
          sum(change&(p[:,4]!=10)),sum(change&(p[:,4]==actual)))
# Exact chain rule on the seven outcome probabilities, paired by intervention.
rng=np.random.default_rng(1219)
sample=rng.integers(0,768,size=(3000,768))
ids=p[:,0].astype(int)-1636
dist=p[:,5:].reshape(-1,6,7)
event=actual!=10
joint=-np.log(dist[np.arange(len(p)),:,actual-4])
risk=-np.log(np.where(event[:,None],1-dist[:,:,6],dist[:,:,6]))
timing=joint-risk
assert np.allclose(timing[~event],0)
count=np.bincount(ids,minlength=768)[sample].sum(1)
for j,k in [(3,1),(5,4)]:
    for name,l in [('joint',joint),('risk',risk),('timing weighted by event rate',timing)]:
        delta=l[:,j]-l[:,k]
        draws=np.bincount(ids,weights=delta,minlength=768)[sample].sum(1)/count
        print(j,k,name,delta.mean(),np.percentile(draws,[2.5,97.5]))
