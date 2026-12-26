"""Predict before running any test suffix. All learned variants share the same rows."""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from timing_fit import labels
root=Path(sys.argv[1])
e=np.loadtxt(root/'early.csv',delimiter=',')
assert e.shape==(2404*12,303) and np.isfinite(e).all() and (e[:,4]==3).all()
assert np.array_equal(e[:,0],np.repeat(np.arange(2404),12))
tr=e[:,0]<1636
ok=e[:,5]==e[:,6]
test=~tr&ok
train=tr&ok
y=labels(root/'train.csv',e[tr])[ok[tr]]
cond=np.eye(6)[(2*e[:,1]+(e[:,2]==1)).astype(int)]
def prior(z):
    return (np.bincount(z-4,minlength=7)+1)/(len(z)+7)
table=np.array([prior(y[mask.astype(bool)]) for mask in cond[train].T])
probs=[cond[test]@table]
op=np.load(root/'features.npy')[(e[:,0]*3+e[:,1]).astype(int)]
v=op[:,3:].reshape(-1,6,4)
assert np.isfinite(op).all()
r=e[:,2,None]
ratio=r*np.where(e[:,3,None]>0,v[:,:,2],v[:,:,3])
direct=np.where(ratio>1,np.arange(4,10),10).min(axis=1)
def scale(x):
    return StandardScaler().fit(x[train]).transform(x)
state=scale(e[:,12:])
# Scale linearized magnitudes by the injected radius, without using axis labels.
dyn=scale(np.column_stack([op[:,:3],np.log1p(r*v[:,:,0]),np.log1p(r*v[:,:,1]),np.arcsinh(ratio)]))
for X in [state,dyn,np.column_stack([state,dyn]),np.column_stack([state,cond*5]),np.column_stack([state,cond*5,dyn])]:
    model=LogisticRegression(C=.0002,max_iter=1000).fit(X[train],y)
    assert np.array_equal(model.classes_,np.arange(4,11))
    probs.append(model.predict_proba(X[test]))
names=['condition','snapshot','operator','both','snapshot_cond','both_cond']
header='board,axis,radius,sign,direct,'+','.join(f'{name}_{t}' for name in names for t in range(4,11))
np.savetxt(root/'predictions.csv',np.column_stack([e[test,:4],direct[test],*probs]),fmt='%.10g',delimiter=',',header=header,comments='')
np.savetxt(root/'eligibility.csv',e[~tr,:7],fmt='%.10g',delimiter=',')
np.savetxt(root/'diagnostics.csv',np.column_stack([e[test,:4],op[test,:3],ratio[test]]),fmt='%.8g',delimiter=',',header='board,axis,radius,sign,gain,cosine,residual,r4,r5,r6,r7,r8,r9',comments='')
