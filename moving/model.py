"""Cross-fitted clean score scenarios and competing guards."""
from pathlib import Path
import sys
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'direction'))
import experiment as ex
from experiment import js,tag,old,new,cache,out,mars,N,M,H,mode

S=64
names=['previous','scale','forecast','point','identity','gap','decoupled','joint']
start=N if mars else 0
archive=out/(tag+'_locked.npz')


def future(root,i):
    if mars:
        return js.read(root,i,'train' if i<N else 'test')[1][...,0]
    return ex.hexdata(root,i,True)[1:,:,:,0]


def record(root,i,w):
    if mars:
        _,z,c,d=js.forecast(root,i,w)
        a,b,_=js.describe(c,d,z)
        base=np.column_stack([a,b])
        c,d=c[...,0],d[...,0]
    else:
        z=ex.hexdata(root,i)[0]
        base=ex.baseline(z)
        c=(z[0]@w[0]).T
        d=((z[1:]-z[:1])@w[1]).transpose(0,2,1)
    ok=ex.eligible(z)
    d=d[ok]
    top=np.argsort(-c,kind='stable')[:,:6]
    win,runner=top[:,:2].T
    t=np.arange(H)
    margin=c[t,win]-c[t,runner]
    amp=np.linalg.norm(d-d.mean(-1,keepdims=True),axis=-1)
    scale=np.column_stack([base[ok],np.broadcast_to(margin,amp.shape),amp])
    u=ex.unit(d)
    cosine=(u[:,t,runner]-u[:,t,win])/np.sqrt(2)
    pert=c+amp[...,None]*u
    adv=pert-pert[:,t,win,None]
    adv[:,t,win]=-np.inf
    direction=np.column_stack([scale,cosine,adv.max(-1)])
    return [base[ok],scale,direction],top,c[t[:,None],top],d[:,t[:,None],top]


def guard(order,gaps,delta):
    # Per-scenario first passage. Keep the order of all horizons in a draw.
    v=np.take_along_axis(delta[:,None],order[None],axis=-1)
    b=v[...,1:]-v[...,:1]-gaps[None]
    peak=b.max(-1)
    change=peak>0
    first=change&(np.cumsum(change,axis=-1)==1)
    return np.column_stack([first.mean(1),change.mean(1),peak.mean(1),
                            np.maximum(peak,0).mean(1)])


def scenario(rec,bank,ids,i):
    base,top,c,d=rec
    k=c.shape[1]
    pool=ids[(ids!=i)&np.isfinite(bank[ids,0,k-1])]
    rng=np.random.default_rng(72319+i)
    sample=c+bank[rng.choice(pool,S),:,:k]
    order=np.argsort(-sample,axis=-1,kind='stable')
    values=np.take_along_axis(sample,order,-1)
    gaps=values[...,:1]-values[...,1:]
    fixed=np.broadcast_to(np.arange(k),order.shape)
    nominal=np.broadcast_to(c[:,:1]-c[:,1:],gaps.shape)
    # One cyclic derangement of entire gap paths leaves both marginals intact.
    broken=np.roll(gaps,1,axis=0)
    x=base+[np.column_stack([base[-1],guard(o,g,d)]) for o,g in
            [(fixed,nominal),(order,nominal),(fixed,gaps),(order,broken),(order,gaps)]]
    pair=np.take_along_axis(np.broadcast_to(top,order.shape),order,-1)[...,:2]
    return x,(top,pair,gaps[...,0],nominal[0,:,0])


def predict():
    out.mkdir(parents=True,exist_ok=True)
    w=ex.fit()
    bank=np.full((N,H,6),np.nan)
    records=[]
    y=[]
    for i in range(N):
        r=record(old,i,w[i%3])
        records.append(r)
        _,top,c,_=r
        clean=future(old,i)[:,0]
        bank[i,:,:c.shape[1]]=np.take_along_axis(clean,top,1)-c
        y.append(ex.truth(old,i)[0])
    ids=np.arange(N)
    train=[scenario(r,bank,ids[i%3::3],i)[0] for i,r in enumerate(records)]
    test=[]; diag={}
    for j in range(M):
        x,a=scenario(record(new,start+j,w[3]),bank,ids,N+j)
        test.append(x)
        for key,v in zip(['top','pair','gap','point'],a):
            diag[key+str(j)]=v
    pred=[]
    for name,A,B in zip(names,zip(*train),zip(*test)):
        a,b=np.vstack(A),np.vstack(B)
        scale=StandardScaler().fit(a)
        clf=LogisticRegression(C=.0002 if mars else 1,max_iter=1000).fit(scale.transform(a),np.concatenate(y))
        assert np.array_equal(clf.classes_,np.arange(1,H+2))
        pred.append(clf.predict_proba(scale.transform(b)))
        print(tag,name,a.shape,b.shape,flush=True)
    assert len(pred)==len(names) and np.isfinite(pred).all()
    np.savez(archive,p=pred,**diag)


if mode=='lock':
    predict()
