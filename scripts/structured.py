"""Contrast envelopes for segmented MarsMV4 forecasts. Fit before suffix replay."""
import sys
from pathlib import Path
import numpy as np
from horizon_fit import N,TOTAL,cut,read,design,rollout,gain,threshold

methods=['ball','shell','projected','unsigned','diagonal','signed','sphere','sphere_top']
tol=1e-4

def columns(w):
    v=np.zeros((6,6,73))
    for t in range(6):
        v[t,t,0]=1
        for i in range(t-1,-1,-1):
            v[t,i]=w[i+1,:73]@v[t,i+1]
    return v

def paths(sq,e,w):
    z=e[0]
    out=[]
    for a in w:
        z=design(z,sq)@a
        spin=z[...,1:].reshape(*z.shape[:2],24,3)
        norm=np.linalg.norm(spin,axis=-1,keepdims=True)
        assert norm.min()>1e-12
        z[...,1:]=(spin/norm).reshape(*z.shape[:2],72)
        out.append(z)
    return np.array([rollout(e[0],sq,w),out])

def measure(sq,e,z,w,v,p):
    # Effective innovations include the known correction of the nominal path.
    err=z[None]-p
    u=err.copy()
    u[:,1:]-=err[:,:-1]@w[None,1:,None,:73,:]
    assert np.allclose(u[0],z-design(np.concatenate([e,z[:-1]]),sq)@w[:,None])
    terms=np.einsum('biwmd,tid->btiwm',u,v)
    score=err[...,0]
    assert np.allclose(terms.sum(2),score,atol=1e-9)
    # Variance proxy on ordered move pairs including self pairs.
    second=2*terms.var(-1).mean(-1)
    joint=2*score.var(-1).mean(-1)
    unsigned=np.ptp(terms[0],axis=-1).sum(1).max(-1)
    signed=np.ptp(score,axis=-1).max(-1)
    assert (signed[0]<=unsigned+1e-9).all()
    k=p[1,...,0].argmax(-1,keepdims=True)
    loss=(score[1].max(-1)-np.take_along_axis(score[1],k,-1)[...,0]).max(-1)
    shell=np.abs(np.linalg.norm(z[...,1:].reshape(-1,3),axis=-1)-1).max()
    ball=np.linalg.norm(u[0],axis=-1).max((1,2))
    projected=np.abs(score[0]).max((1,2))
    return second,joint,np.array([ball,ball,projected,unsigned,signed[0],signed[0],signed[1],loss]),shell

def observe(root,i,w,v):
    sq,e=read(root,i,'early')
    s,z=read(root,i,'train' if i<N else 'test')
    assert np.array_equal(sq,s)
    return measure(sq,e,z,w,v,paths(sq,e,w))

def shell_bound(p,v,b):
    # Bound each ordered move contrast through every earlier cut.
    D=[]
    for t in range(6):
        costs=2*b*np.linalg.norm(v[t],axis=1)
        candidates=[costs.sum()]
        for i in range(t):
            a=v[t,i,1:]
            width=2*(1+tol)*np.linalg.norm(a.reshape(24,3),axis=1).sum()
            shift=np.ptp(p[i,...,1:]@a,axis=-1).max()
            candidates.append(costs[i+1:].sum()+abs(v[t,i,0])*D[i]+width+shift)
        D.append(min(candidates))
    return np.array(D)

def fit(root,w,v):
    moment=np.zeros((2,6,6))
    full=np.zeros((2,6))
    for i in range(cut):
        a,h,_,s=observe(root,i,w,v)
        assert s<=tol
        moment+=a/cut
        full+=h/cut
    diag=np.sqrt(moment.sum(2))
    signed=np.sqrt(full)
    g=gain(w)
    scale=np.array([np.ones(6),np.ones(6),g,signed[0],diag[0],signed[0],signed[1],signed[1]])
    assert scale.min()>0
    values=[]
    for i in range(cut,N):
        _,_,r,s=observe(root,i,w,v)
        assert s<=tol
        values.append((r/scale).max(1))
    values=np.array(values)
    q=np.sort(values,axis=0)[int(np.ceil(.9*(N-cut+1)))-1]
    assert np.allclose(q[[0,2]],np.load(root/'model.npz')['cal'])
    bounds=q[:,None]*scale
    bounds[:3]*=2
    bounds[:2]*=g
    assert (bounds[5]<=bounds[3]+1e-9).all()
    assert (bounds[7]<=bounds[6]+1e-9).all()
    np.savetxt(root/'calibration.csv',values,delimiter=',',header=','.join(methods),comments='')
    np.savetxt(root/'envelopes.csv',np.column_stack([q,scale,bounds]),delimiter=',',
               header='q,'+','.join(f'{a}{t}' for a in ['scale','width'] for t in range(4,10)),comments='')
    return q,bounds

def predict(root,w,v,q,bounds):
    e=np.loadtxt(root/'eligibility.csv',delimiter=',')
    ok=e[:,5]==e[:,6]
    rows=[]
    for i in range(N,TOTAL):
        sq,z=read(root,i,'early')
        p=paths(sq,z,w)
        widths=bounds.copy()
        widths[1]=shell_bound(p[0],v,q[0])
        assert (widths[1]<=widths[0]+1e-9).all()
        block=[]
        for path in p:
            event,d=threshold(path[...,0],np.ones(6))
            block.extend([event,2*d])
        rows.append(np.column_stack(block+[np.broadcast_to(widths[1],(12,6))]))
    header='board,axis,radius,sign,'+','.join(f'{k}{t}' for k in ['event','D','sphere_event','sphere_D','shell'] for t in range(4,10))
    np.savetxt(root/'locked.csv',np.column_stack([e[ok,:4],np.vstack(rows)[ok]]),delimiter=',',header=header,comments='')

if __name__=='__main__':
    root=Path(sys.argv[1])
    w=np.load(root/'model.npz')['W'][-1]
    v=columns(w)
    q,bounds=fit(root,w,v)
    print('calibrated widths',bounds,flush=True)
    predict(root,w,v,q,bounds)
