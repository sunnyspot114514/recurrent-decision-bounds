"""Decide training schedules from update 3. No test outcomes or intermediate test states."""
from pathlib import Path
import sys
import numpy as np
from sampling import phi,read,signal
from sampling_score import rows

def pressure(x):
    z=x[...,0]
    a=z[0].argmax()
    gaps=z[:,a,None]-z
    mask=np.arange(z.shape[1])!=a
    assert (gaps[0,mask]>0).all()
    return (1-gaps[1:,mask]/gaps[0,mask]).max(1)

def plans(scores):
    # Consecutive +/- probes have identical radius and axis.
    x=scores.reshape(64,6,2)
    hot=x[:,:,0]>=x[:,:,1]
    rng=np.random.default_rng(5813)
    arms={'active':hot,'reverse':~hot}
    for i in range(8):
        arms['random'+str(i)]=rng.integers(0,2,size=hot.shape).astype(bool)
    for key,p in arms.items():
        second=np.full((64,13),5,int)
        second[:,1::2]=np.where(p,5,7)
        second[:,2::2]=np.where(p,7,5)
        assert (second.sum(1)==77).all()
        assert (second[:,1::2]+second[:,2::2]==12).all()
        yield key,second

def weights(train,second):
    # First target always 4. Fit three maps and the pooled ablation.
    buckets=[[],[],[]]
    for (s,z),u in zip(train,second):
        for k,t in enumerate([4,5,7]):
            j=np.arange(13) if t==4 else np.flatnonzero(u==t)
            a=phi(z[t-4,j],s,True).reshape(-1,162)
            b=z[t-3,j].reshape(-1,73)
            buckets[k].append((a,b))
    def fit(pairs):
        x,y=map(np.vstack,zip(*pairs))
        G=x.T@x
        return np.linalg.solve(G+.01*np.diag(np.maximum(G.diagonal(),1e-6)),x.T@y)
    a,b,c=map(fit,buckets)
    yield '',[a,b,b,c,c,c]
    yield '_pool',[fit(sum(buckets,[]))]*6

def run(root,folder):
    cuts=[read(root,i,'early') for i in range(64)]
    scores=np.array([pressure(x[0]) for s,x in cuts])
    schedules=dict(plans(scores))
    rows(folder/'allocation.csv','board,probe,pressure,'+','.join(schedules),
        ([i,j,scores[i,j-1] if j else '',*[u[i,j] for u in schedules.values()]] for i in range(64) for j in range(13)))
    train=[]
    for i,(s,e) in enumerate(cuts):
        t,y=read(root,i,'train')
        assert np.array_equal(s,t)
        train.append((s,np.concatenate([e,y])))
    early=[read(root,i,'early') for i in range(2404,3172)]
    sq=np.concatenate([s for s,_ in early])
    state=np.concatenate([e[0] for _,e in early],axis=1)
    bounds=np.cumsum([0]+[len(s) for s,_ in early])
    meta=np.loadtxt(root/'early.csv',delimiter=',',usecols=range(7))[-9216:]
    assert (meta[:,0]==np.repeat(np.arange(2404,3172),12)).all() and (meta[:,4]==3).all()
    ok=meta[:,5]==meta[:,6]
    output={'ids':meta[ok,:4]}
    for name,second in schedules.items():
        for suffix,ws in weights(train,second):
            x=state
            path=[]
            for w in ws:
                x=phi(x,sq,True)@w
                path.append(x[...,0])
            logits=np.stack(path)
            g=np.vstack([signal(logits[:,:,i:j]) for i,j in zip(bounds,bounds[1:])])[ok]
            assert np.isfinite(g).all()
            first=np.where(g<0,np.arange(4,10),10).min(1)
            rank=np.argsort(np.argsort(g.min(1),kind='stable'))
            output[name+suffix]=np.column_stack((first,rank,g.argmin(1)+4)).astype(np.int16)
    np.savez_compressed(folder/'active.npz',**output)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
