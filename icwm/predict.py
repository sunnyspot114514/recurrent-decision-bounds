"""Only read cut states and the first two post-cut transitions on training boards."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from horizon_fit import design
from crossing_signal import signal
if __name__=="__main__": root=Path(sys.argv[1])
def load(i,kind):
    n=1 if kind=='early' else 2
    if n==2: assert i<64
    a=np.fromfile(root/f'{kind}_{i}.bin',np.float32).reshape(n,13,-1,74).astype(float)
    sq=a[0,0,:,0].astype(int)
    assert (a[...,0]==sq).all() and np.isfinite(a).all()
    z=a[...,1:]
    z[...,0]-=z[...,0].mean(-1,keepdims=True)
    return sq,z

def phi(x,sq,quad):
    a=design(x,sq)
    return np.concatenate([a,x[...,1:]**2],-1) if quad else a

def fit(n,quad,step=slice(None)):
    X=[];Y=[]
    for i in range(n):
        s,e=load(i,'early')
        q,z=load(i,'train')
        assert np.array_equal(s,q)
        x=np.concatenate((e,z[:1]))
        X.append(phi(x[step],s,quad).reshape(-1,162 if quad else 90))
        Y.append(z[step].reshape(-1,73))
    a,b=np.vstack(X),np.vstack(Y)
    G=a.T@a
    return np.linalg.solve(G+.01*np.diag(np.maximum(G.diagonal(),1e-6)),a.T@b)

def roll(s,x,weights,mode):
    # c is the predicted reference. d is a collection of signed defects.
    c=x[:1].copy()
    d=x[1:]-c
    scores=[]
    for t in range(6):
        W=weights[min(t,1)]
        nxt=phi(c,s,mode!='affine')@W
        delta=d@W[:73]
        if mode!='affine':
            h=2*c[...,1:]*d[...,1:]
            if mode=='secant': h+=d[...,1:]**2
            delta+=h@W[90:]
        c,d=nxt,delta
        scores.append(np.concatenate((c,c+d))[...,0])
    a=np.array(scores)
    assert np.isfinite(a).all()
    return signal(a)

def main():
    early=np.loadtxt(root/'early.csv',delimiter=',',usecols=range(7))[-9216:]
    assert (early[:,0]==np.repeat(np.arange(2404,3172),12)).all()
    ok=early[:,5]==early[:,6]
    out={'ids':early[ok,:4]}
    for n,split in [(8,False),(64,False),(64,True)]:
        steps=[0,1] if split else [slice(None)]*2
        w=[fit(n,False,j) for j in steps]
        v=[fit(n,True,j) for j in steps]
        for mode in ('affine','tangent','secant'):
            z=[]
            for i in range(2404,3172):
                s,x=load(i,'early')
                assert np.array_equal(s[x[0,:,:,0].argmax(1)],np.r_[early[(i-2404)*12,5],early[early[:,0]==i,6]])
                z.append(roll(s,x[0],w if mode=='affine' else v,mode))
            out[mode+str(n)+('_phase' if split else '')]=np.vstack(z)[ok]
    np.savez_compressed('predictions.npz',**out)
if __name__=='__main__': main()
