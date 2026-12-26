"""Fit affine step maps, compute sharp product-ball horizons before test replay."""
from pathlib import Path
import sys
import numpy as np
from joint_states import N,TOTAL,read
names=['pooled','switch','segments','step','cal']
groups=[[0]*6,[0,1,1,1,1,1],[0,1,1,2,2,2],list(range(6)),[0,1,1,2,2,2]]
cut=2000

def design(x,sq):
    u=np.minimum(sq%8,7-sq%8)
    v=np.minimum(sq//8,7-sq//8)
    geom=np.eye(16)[4*np.minimum(u,v)+np.maximum(u,v)]
    return np.concatenate([x,np.broadcast_to(geom,(*x.shape[:-1],16)),np.ones((*x.shape[:-1],1))],axis=-1)

def fit(root):
    G=np.zeros((6,90,90));B=np.zeros((6,90,73))
    for i in range(N):
        sq,e=read(root,i,'early')
        s,z=read(root,i,'train')
        assert np.array_equal(s,sq)
        x=design(np.concatenate((e,z[:-1])),sq).reshape(6,-1,90)
        xt=x.transpose(0,2,1)
        G+=xt@x;B+=xt@z.reshape(6,-1,73)
        if i==cut-1:Gc,Bc=G.copy(),B.copy()
    maps=[]
    for name,g in zip(names,groups):
        U,V=(Gc,Bc) if name=='cal' else (G,B)
        weights=[]
        for k in sorted(set(g)):
            gram=U[np.array(g)==k].sum(0)
            weights.append(np.linalg.solve(gram+.01*np.diag(np.maximum(gram.diagonal(),1e-6)),V[np.array(g)==k].sum(0)))
        maps.append(np.array(weights)[g])
    return np.array(maps)

def gain(w):
    # Stored states are rows. Backpropagate the score unit column.
    ans=[]
    for t in range(6):
        v=np.eye(73)[0]
        amount=0.
        for j in range(t,-1,-1):
            amount+=np.linalg.norm(v)
            v=w[j,:73]@v
        ans.append(amount)
    return np.array(ans)

def rollout(z,sq,w):
    path=[]
    for W in w:
        z=design(z,sq)@W
        path.append(z)
    return np.array(path)

def threshold(scores,G):
    # scores is [step,world,square]. With ties adverse, a possible winner
    # need only be within twice the attainable score radius of the maximum.
    deficit=scores.max(2,keepdims=True)-scores
    gaps=np.partition(deficit,1,axis=2)[:,:,1]
    winner=scores.argmax(2)
    changed=winner[:,1:]!=winner[:,:1]
    match=np.minimum(gaps[:,1:],gaps[:,:1])
    split=np.maximum(deficit[:,1:],deficit[:,:1]).min(2)
    return changed.T,(np.where(changed,split,match)/(2*G[:,None])).T

def residual(w,sq,e,z):
    prev=np.concatenate((e,z[:-1]))
    err=z-design(prev,sq)@w[:,None,:,:]
    return np.linalg.norm(err,axis=-1).max(axis=(1,2))

def calibrate(root,w,g):
    radii=[]
    for i in range(cut,N):
        sq,e=read(root,i,'early')
        _,z=read(root,i,'train')
        projected=np.abs((rollout(e[0],sq,w)-z)[:,:,:,0]).max(axis=(1,2))/g
        radii.append([residual(w,sq,e,z).max(),projected.max()])
    return np.sort(radii,axis=0)[int(np.ceil(.9*(N-cut+1)))-1]

def main(root):
    W=fit(root)
    gains=np.array([gain(w) for w in W])
    cal=calibrate(root,W[-1],gains[-1])
    print('gains',gains,'calibration',cal,flush=True)
    np.savez(root/'model.npz',W=W,gains=gains,cal=cal)
    out=[]
    for i in range(N,TOTAL):
        sq,e=read(root,i,'early')
        block=[]
        for w,g in zip(W,gains):
            changed,r=threshold(rollout(e[0],sq,w)[:,:,:,0],g)
            block.append(np.column_stack([changed,r]))
        out.append(np.column_stack(block))
    ids=np.loadtxt(root/'eligibility.csv',delimiter=',')
    ok=ids[:,5]==ids[:,6]
    head='board,axis,radius,sign,'+','.join(f'{n}_{k}{t}' for n in names for k in ('event','critical') for t in range(4,10))
    np.savetxt(root/'forecasts.csv',np.column_stack([ids[ok,:4],np.vstack(out)[ok]]),fmt='%.12g',delimiter=',',header=head,comments='')
    with open(root/'model_summary.csv','w') as f:
        f.write('model,g4,g5,g6,g7,g8,g9,ball90,projected90\n')
        for n,g in zip(names,gains):
            f.write(n+','+','.join(map(str,g))+','+(','.join(map(str,cal)) if n=='cal' else ',')+'\n')
if __name__=='__main__':
    main(Path(sys.argv[1]))
