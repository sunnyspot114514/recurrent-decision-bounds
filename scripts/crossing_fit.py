"""Fixed timing ablations, sphere-path calibration and pre-replay lock."""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from joint_states import N,TOTAL,read
from structured import cut,paths
from timing_fit import labels
from crossing_signal import signal,features
root=Path(sys.argv[1])
e=np.loadtxt(root/'early.csv',delimiter=',')
ok=e[:,5]==e[:,6]
tr=e[:,0]<N
train=ok&tr
test=ok&~tr
y=labels(root/'train.csv',e[tr])[ok[tr]]
x=np.load(root/'cross_features.npz')
g=x['signals']
assert g.shape==(TOTAL*12,13)
blocks=[x['base']]
groups=[features(g[:,:7]),features(g[:,[0,7,8,9,10,11,12]])]
out=[e[test,:4],g[test]]
head=['board','axis','radius','sign','g3']+[f'{a}{t}' for a in ('joint','quad') for t in range(4,10)]
for k,key in enumerate(['margin','speed','curvature']):
    blocks.extend(group[k] for group in groups)
    X=np.column_stack(blocks)
    scaler=StandardScaler().fit(X[train])
    clf=LogisticRegression(C=.0002,max_iter=1000).fit(scaler.transform(X[train]),y)
    assert np.array_equal(clf.classes_,np.arange(4,11))
    out.append(clf.predict_proba(scaler.transform(X[test])))
    head.extend(f'{key}{t}' for t in range(4,11))
w=np.load(root/'model.npz')['W'][-1]
cal=[]
sphere=[]
for i in range(cut,TOTAL):
    sq,z=read(root,i,'early')
    forecast=signal(paths(sq,z,w)[1,...,0])
    if i<N:
        s,true=read(root,i,'train')
        assert np.array_equal(s,sq)
        error=np.abs(signal(true[...,0])-forecast)
        cal.append(error.max(0))
    else:
        sphere.append(forecast)
out.append(np.vstack(sphere)[ok[~tr]])
head.extend(f'sphere{t}' for t in range(4,10))
np.savetxt(root/'calibration.csv',cal,delimiter=',',header='e4,e5,e6,e7,e8,e9',comments='')
np.savetxt(root/'locked.csv',np.column_stack(out),delimiter=',',header=','.join(head),comments='')
