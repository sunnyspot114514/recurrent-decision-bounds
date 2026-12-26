"""Audit saved envelopes. With model and raw states, construct adversarial paths."""
import sys
from pathlib import Path
import numpy as np
from horizon_fit import N,TOTAL,names,read,rollout

root=Path(sys.argv[1])
def load(name):
    return np.loadtxt(root/(name+'.csv'),delimiter=',',skiprows=1)
errors=load('errors')
assert errors.shape==(768*len(names),22)
assert np.all(errors[:,10:16]<=errors[:,16:]+1e-8)
cal=errors[errors[:,1]==4]
levels=np.loadtxt(root/'model_summary.csv',delimiter=',',skiprows=5,usecols=(7,8))
print('Covered boards', (cal[:,2:4]<=levels).sum(0))
f=load('forecasts')
q=f[:,4:].reshape(len(f),5,12)
e=np.loadtxt(root/'eligibility.csv',delimiter=',')
ok=e[:,5]==e[:,6]
test=np.loadtxt(root/'test.csv',delimiter=',').reshape(-1,6,12,7)
assert (test[:,:,:,4]==np.arange(4,10)[None,:,None]).all()
truth=(test[:,:,:,5]!=test[:,:,:,6]).transpose(0,2,1).reshape(-1,6)[ok]
r=errors.reshape(768,5,22)[f[:,0].astype(int)-N]
assert (r[:,:,0]==f[:,0,None]).all()
assert (r[:,:,1]==np.arange(5)).all()
wrong=q[:,:,:6]!=truth[:,None,:]
assert not (wrong & (q[:,:,6:]>r[:,:,3,None]+1e-8)).any()
assert (r[:,:,3]<=r[:,:,2]+1e-8).all()
print('First-step and two-step certificates',[(q[:,4,6:6+h].min(1)[:,None]>levels).sum(0) for h in [1,2]])
if not (root/'model.npz').exists():sys.exit()
m=np.load(root/'model.npz')
w=m['W'][2]
attained=[]
for t in range(6):
    units=[]
    v=np.eye(73)[0]
    for k in range(t,-1,-1):
        units.append(v/max(np.linalg.norm(v),1e-20))
        v=w[k,:73]@v
    delta=np.zeros(73)
    for k,u in enumerate(reversed(units)):
        assert np.linalg.norm(u)<=1+1e-12
        delta=delta@w[k,:73]+u
    attained.append(delta[0])
assert np.allclose(attained,m['gains'][2])
count=0
for i in range(N,TOTAL):
    sq,z=read(root,i,'early')
    scores=rollout(z[0],sq,w)[:,:,:,0]
    sel=ok.reshape(-1,12)[i-N]
    pair=np.stack([np.broadcast_to(scores[:,:1],scores[:,1:].shape),scores[:,1:]],axis=2)[:,sel]
    deficit=pair.max(-1,keepdims=True)-pair
    saved=q[f[:,0]==i,2]
    changed=saved[:,:6].T.astype(bool)
    R=saved[:,6:].T*np.array(attained)[:,None]
    # Just below threshold, all pairs of possible winners give the nominal bit.
    poss=deficit<=2*R[:,:,None,None]*(1-1e-7)
    overlap=(poss[:,:,0]&poss[:,:,1]).any(-1)
    fixed=(poss.sum(-1)==1).all(-1)&overlap
    assert np.where(changed,~overlap,fixed)[R>0].all()
    # Above it, promote the common target or the runner-up in the weaker world.
    target=deficit.max(2).argmin(-1)
    runner=deficit.argsort(axis=-1)[...,1]
    weak=np.partition(deficit,1,axis=-1)[...,1].argmin(-1)
    choose=np.where(changed[...,None],target[...,None],runner)
    signs=np.where(choose[...,None]==np.arange(len(sq)),1.,-1.)
    signs*= (changed[...,None]|(weak[...,None]==np.arange(2)))[...,None]
    winners=(pair+signs*(R[:,:,None,None]*(1+1e-7)+1e-9)).argmax(-1)
    assert ((winners[:,:,0]!=winners[:,:,1])!=changed).all()
    count+=changed.size
print('Opposite agreement witnesses',count)
