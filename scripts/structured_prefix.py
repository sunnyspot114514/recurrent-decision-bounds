"""Exploratory split calibration of first bit error, with fixed confidence paths."""
from pathlib import Path
import numpy as np
import sys,csv
from structured import paths,N,cut,read,threshold,methods

root=Path(sys.argv[1])
def load(name,skip=1):
    return np.loadtxt(root/(name+'.csv'),delimiter=',',skiprows=skip)
env=load('envelopes')
scale=env[:,1:7]
def confidence(d):
    # [trial, path, time]. Gap-only controls use the same nominal paths.
    return np.minimum.accumulate(np.concatenate([d,d/scale[[5,6]]],axis=1),axis=2)
def first_error(c,wrong):
    return np.where(wrong[:,[0,1,0,1]],c,0).max(2)
if (root/'model.npz').exists():
    w=np.load(root/'model.npz')['W'][-1]
    rows=[]
    for i in range(cut,N):
        sq,e=read(root,i,'early')
        _,z=read(root,i,'train')
        k=e[0,...,0].argmax(-1)
        ok=k[0]==k[1:]
        top=z[...,0].argmax(-1)
        true=(top[:,1:]!=top[:,:1]).T
        pred,r=map(np.array,zip(*(threshold(p[...,0],np.ones(6)) for p in paths(sq,e,w))))
        c=confidence(2*r.transpose(1,0,2))
        rows.append(first_error(c,pred.transpose(1,0,2)!=true[:,None])[ok].max(0,initial=0))
    np.savetxt(root/'first_cal.csv',rows,delimiter=',',header='gap,sphere_gap,signed,sphere',comments='')
cal=load('first_cal')
assert cal.shape==(404,4)
a=load('locked')
ids=a[:,0].astype(int)-N
e=load('eligibility',0)
test=load('test',0).reshape(-1,6,12,7)
true=(test[:,:,:,5]!=test[:,:,:,6]).transpose(0,2,1).reshape(-1,6)[e[:,5]==e[:,6]]
pred=a[:,4:28].reshape(-1,2,2,6)[:,:,0].astype(bool)
d=a[:,4:28].reshape(-1,2,2,6)[:,:,1]
c=confidence(d)
err=first_error(c,pred!=true[:,None])
with (root/'first.csv').open('w') as out:
    wr=csv.writer(out,lineterminator='\n')
    wr.writerow('level,rule,q,boards_safe,h1,h2,h3,h4,h5,h6,wrong_any,wrong_h1,wrong_h2,wrong_h6,changes_in_prefix,exact_in_prefix'.split(','))
    for level in [.9,.95,.975]:
        q=np.sort(cal,axis=0)[int(np.ceil(level*405))-1]
        for j,name in enumerate(['gap','sphere_gap','signed','sphere']):
            mask=c[:,j]>q[j]
            wrong=np.maximum.accumulate(pred[:,j%2]!=true,axis=1)&mask
            bad=wrong.any(1)
            assert np.array_equal(bad,err[:,j]>q[j])
            changed=(true&mask).any(1)
            exact=(true&mask&~wrong).any(1)
            wr.writerow([level,name,q[j],768-len(np.unique(ids[bad])),*mask.sum(0),bad.sum(),
                         *wrong[:,[0,1,5]].sum(0),changed.sum(),exact.sum()])
# Increasing the calibration rank trades scope for coverage. No test-based rank selection.
stat=load('audit')[:,2:].reshape(768,-1,6)
values=load('calibration')
with (root/'sensitivity.csv').open('w') as out:
    wr=csv.writer(out,lineterminator='\n')
    wr.writerow(['level','rule','covered_boards','h1','h2','wrong_any'])
    for level in [.9,.95,.975]:
        q=np.sort(values,axis=0)[int(np.ceil(level*405))-1]
        for j in [0,2,3,4,5,6,7]:
            width=env[j,7:]*q[j]/env[j,0]
            k=int(j>=6)
            mask=np.minimum.accumulate(d[:,k]>width,axis=1)
            bad=(mask&(pred[:,k]!=true)).any(1)
            covered=(stat[:,j]<=q[j]*scale[j]).all(1)
            assert not (bad&covered[ids]).any()
            wr.writerow([level,methods[j],covered.sum(),*mask[:,:2].sum(0),bad.sum()])
