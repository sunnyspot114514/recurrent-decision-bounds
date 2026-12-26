"""Horizon-specific multi-output ridge on all legal squares. No test suffix access in fit."""
import numpy as np
N=2404
TOTAL=3172

def read(root,i,mode):
    n=1 if mode=='early' else 6
    raw=np.fromfile(root/f'{mode}_{i}.bin',dtype=np.float32).reshape(n,13,-1,74).astype(float)
    squares=raw[0,0,:,0]
    assert np.all(raw[:,:,:,0]==squares) and np.all(np.diff(squares)>0)
    z=raw[:,:,:,1:]
    z[:,:,:,0]-=z[:,:,:,0].mean(2,keepdims=True)
    return squares.astype(int),z

def inputs(sq,z):
    # One row per legal move. Add pooled context and square geometry to clean features.
    c=z[0]
    d=z[1:]-c
    a=np.minimum(sq%8,7-sq%8)
    b=np.minimum(sq//8,7-sq//8)
    geom=np.eye(16)[4*np.minimum(a,b)+np.maximum(a,b)]
    cx=np.column_stack((c,c[:,1:]**2,np.broadcast_to(c.mean(0),c.shape),geom,np.ones(len(sq))))
    # All terms vanish for a zero perturbation.
    dx=np.concatenate((d,d[:,:,1:]*c[None,:,1:],np.broadcast_to(d.mean(1,keepdims=True),d.shape)),axis=-1)
    return cx,dx.reshape(-1,dx.shape[-1])

def moments(root):
    # Three disjoint board folds. Sufficient statistics accumulated in batches.
    stats=[[],[]]
    for fold in range(3):
        for channel in (0,1):
            xx=xy=None
            ids=np.arange(fold,N,3)
            for start in range(0,len(ids),48):
                X,Y=[],[]
                for i in ids[start:start+48]:
                    sq,z=read(root,i,'early')
                    s,q=read(root,i,'train')
                    assert np.array_equal(sq,s)
                    X.append(inputs(sq,z[0])[channel])
                    target=q[:,0:1] if channel==0 else q[:,1:]-q[:,0:1]
                    Y.append(target.transpose(1,2,0,3).reshape(-1,438))
                x=np.vstack(X);y=np.vstack(Y)
                if xx is None:
                    xx=x.T@x;xy=x.T@y
                else:
                    xx+=x.T@x;xy+=x.T@y
            stats[channel].append((xx,xy))
    return stats

def fit(stats,exclude):
    weights=[]
    for folds in stats:
        gram,cross=[sum(pair[j] for k,pair in enumerate(folds) if k!=exclude) for j in (0,1)]
        # Penalize each coefficient in proportion to training feature energy.
        weights.append(np.linalg.solve(gram+.01*np.diag(np.maximum(gram.diagonal(),1e-6)),cross))
    return weights

def forecast(root,i,w):
    sq,z=read(root,i,'early')
    x,d=inputs(sq,z[0])
    clean=(x@w[0]).reshape(len(sq),6,73).transpose(1,0,2)
    delta=(d@w[1]).reshape(12,len(sq),6,73).transpose(0,2,1,3)
    return sq,z[0],clean,delta

def describe(c,d,early):
    # c: horizon x legal squares x (score,spins). d: probe x horizon x squares x 73.
    score=c[:,:,0]
    change=d[:,:,:,0]
    order=np.argsort(-score,axis=1,kind='stable')
    w=order[:,0]
    idx=np.arange(6)
    margin=score[idx,w]-score[idx,order[:,1]]
    pert=score+change
    other=pert.copy()
    other[:,idx,w]=-np.inf
    gap=pert[:,idx,w]-other.max(axis=2)
    shift=np.linalg.norm(c[:,:,1:]-early[0,:,1:],axis=(1,2))
    length=np.linalg.norm(d[:,:,:,1:],axis=(2,3))
    clean=np.stack([margin,shift,w!=early[0,:,0].argmax(),np.log(np.exp(score-score.max(1,keepdims=True)).sum(1))],axis=1)
    move=np.stack([gap,margin-gap,change.max(2)-change.min(2),length,np.abs(gap)/(margin+.1)],axis=2)
    return np.broadcast_to(clean.flatten(),(12,24)),move.reshape(12,-1),gap

def crossfit(root):
    stats=moments(root)
    weights=[fit(stats,k) for k in range(4)]
    out=[]
    for i in range(TOTAL):
        sq,z,c,d=forecast(root,i,weights[i%3 if i<N else 3])
        frozen_c=np.broadcast_to(z[0],c.shape)
        frozen_d=np.broadcast_to((z[1:]-z[0])[:,None],d.shape)
        a,b,gap=describe(c,d,z)
        _,only_c,_=describe(c,frozen_d,z)
        _,only_d,_=describe(frozen_c,d,z)
        fixed_a,fixed_b,_=describe(frozen_c,frozen_d,z)
        direct=np.where(gap<0,np.arange(4,10),10).min(1)
        out.append(np.column_stack([direct,a,b,only_c,only_d,fixed_a[:,:4],fixed_b[:,:5]]))
    np.savez(root/'coefficients.npz',c=weights[3][0],d=weights[3][1])
    return np.vstack(out)
