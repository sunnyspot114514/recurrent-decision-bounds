"""Predict before running any test suffix. All learned variants share the same rows."""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from timing_fit import labels
root=Path(sys.argv[1])
e=np.loadtxt(root/'early.csv',delimiter=',')
assert e.shape==(3172*12,303) and np.isfinite(e).all() and (e[:,4]==3).all()
assert np.array_equal(e[:,0],np.repeat(np.arange(3172),12))
tr=e[:,0]<2404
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
from joint_states import crossfit
print('Cross-fitting horizon predictors',flush=True)
f=crossfit(root)
assert np.isfinite(f).all()
# Fixed, shared regularization. Append horizon features to the previous classifier.
joint=scale(f[:,1:55])
clean_only=scale(np.column_stack([f[:,1:25],f[:,55:85]]))
delta_only=scale(f[:,85:115])
static=scale(f[:,115:])
baseline=np.column_stack((state,dyn))
names=['condition','snapshot','operator','both','joint','clean_only','delta_only','augmented','static']
for name,X in zip(names[1:],[state,dyn,baseline,joint,clean_only,delta_only,np.column_stack((baseline,joint)),static]):
    print('Training',name,flush=True)
    model=LogisticRegression(C=.0002,max_iter=1000).fit(X[train],y)
    assert np.array_equal(model.classes_,np.arange(4,11))
    probs.append(model.predict_proba(X[test]))
header='board,axis,radius,sign,direct_frozen,direct_joint,'+','.join(f'{name}_{t}' for name in names for t in range(4,11))
np.savetxt(root/'predictions.csv',np.column_stack([e[test,:4],direct[test],f[test,0],*probs]),fmt='%.7g',delimiter=',',header=header,comments='')
np.savetxt(root/'eligibility.csv',e[~tr,:7],fmt='%.10g',delimiter=',')
