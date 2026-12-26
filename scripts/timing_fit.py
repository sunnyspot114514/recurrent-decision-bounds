"""Step-3 forecasts. No test outcomes are read here."""
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def early(root):
    e=np.loadtxt(root/'early.csv',delimiter=',')
    assert e.shape==(1124*12,27) and np.isfinite(e).all()
    assert np.array_equal(e[:,0],np.repeat(np.arange(1124),12))
    assert (e[:,4]==3).all()
    return e

def labels(path,e):
    y=np.loadtxt(path,delimiter=',').reshape(-1,6,12,7).transpose(0,2,1,3).reshape(-1,6,7)
    assert (y[:,:,:4]==e[:,None,:4]).all() and (y[:,:,4]==np.arange(4,10)).all()
    return np.where(y[:,:,5]!=y[:,:,6],np.arange(4,10),10).min(axis=1)

if __name__=='__main__':
    root=Path(sys.argv[1])
    e=early(root)
    tr=e[:,0]<768
    ok=e[:,5]==e[:,6]
    y=labels(root/'train.csv',e[tr])[ok[tr]]
    test=~tr&ok
    conditions=np.eye(6)[(2*e[:,1]+(e[:,2]==1)).astype(int)]
    def prior(z):
        return (np.bincount(z-4,minlength=7)+1)/(len(z)+7)
    probs=[np.tile(prior(y),(test.sum(),1))]
    table=np.array([prior(y[mask.astype(bool)]) for mask in conditions[tr&ok].T])
    probs.append(conditions[test]@table)
    # Compare the intervention alone, diagnostic readout, state dynamics and both.
    read=np.column_stack((np.log(np.maximum(e[:,7:10],1e-5)),e[:,10:12],e[:,8]-e[:,7]))
    for X in [read,e[:,12:],np.column_stack((read,e[:,12:]))]:
        X=StandardScaler().fit(X[tr&ok]).transform(X)
        X=np.column_stack((conditions,X))
        m=LogisticRegression(C=.04,max_iter=1000).fit(X[tr&ok],y)
        assert np.array_equal(m.classes_,np.arange(4,11))
        probs.append(m.predict_proba(X[test]))
    names=['prior','condition','readout','state','combined']
    header='board,axis,radius,sign,'+','.join(f'{name}_{t}' for name in names for t in range(4,11))
    np.savetxt(root/'predictions.csv',np.column_stack([e[test,:4],*probs]),fmt='%.10g',delimiter=',',header=header,comments='')
