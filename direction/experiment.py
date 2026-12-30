"""Board-cross-fitted forecasts, followed by a separate suffix evaluation."""
import csv
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import joint_states as js

mode,tag=sys.argv[1:3]
old,new,cache,out=map(Path,sys.argv[3:])
mars=tag=='mars'
N,M,H=(2404,768,6) if mars else (256,256,3)
names=['previous','scale','frozen','shifted','forecast']
if not mars:
    files={}
    for root,num in [(old,512),(new,256)]:
        file=root/(tag+'.bin')
        shape=tuple(np.fromfile(file,'<i4',5))
        assert shape==(num,5,5,105,113)
        files[root]=np.memmap(file,dtype='<f4',mode='r',offset=20,shape=shape)


def hexdata(root,i,train=False):
    x=files[root][i,1:5 if train else 2].astype(float)
    x[...,0]-=x[...,0].mean(-1,keepdims=True)
    return x


def eligible(z):
    a=z[...,0].argmax(-1)
    return a[1:]==a[0]


def truth(root,i):
    if mars:
        s,z=js.read(root,i,'early')
        t,x=js.read(root,i,'train' if i<N else 'test')
        assert np.array_equal(s,t)
        z=z[0]
    else:
        q=hexdata(root,i,True)
        z,x=q[0],q[1:]
    ok=eligible(z)
    top=x[...,0].argmax(-1)
    diff=(top[:,1:]!=top[:,:1])[:,ok]
    y=np.where(diff,np.arange(1,H+1)[:,None],H+1).min(0)
    response=(x[:,1:,:,0]-x[:,:1,:,0])[:,ok].transpose(1,0,2)
    return y,(y<=H)&~diff[-1],unit(response)


def fit():
    if mars:
        return [(p['clean'],p['response']) for p in
                [np.load(cache/(k+'.npz')) for k in ('fold0','fold1','fold2','maps')]]
    g=np.zeros((3,2,113,113))
    b=np.zeros((3,2,113,H))
    for i in range(N):
        x=hexdata(old,i,True)
        for j,v in enumerate([x[:,:1],(x[:,1:]-x[:,:1])[:,eligible(x[0])]]):
            a=v[0].reshape(-1,113)
            g[i%3,j]+=a.T@a
            b[i%3,j]+=a.T@v[1:,:,:,0].reshape(H,-1).T
    def ridge(G,B):
        return np.linalg.solve(G+.01*np.diag(np.maximum(G.diagonal(),1e-10)),B)
    return [[ridge(G,B) for G,B in zip(g[np.arange(3)!=k].sum(0),b[np.arange(3)!=k].sum(0))]
            for k in range(4)]


def baseline(x):
    z=x[...,0]
    top=z[0].argmax()
    gaps=z[:,top,None]-z
    diff=gaps[1:]-gaps[:1]
    rank=np.argsort(gaps[0])[1]
    gaps[:,top]=np.inf
    return np.column_stack([np.full(len(z)-1,gaps[0,rank]),gaps[1:].min(1),
                            diff[:,rank],abs(diff).max(1),diff.std(1),
                            np.linalg.norm(x[1:,:,1:]-x[:1,:,1:],axis=(1,2))])


def unit(d):
    v=d-d.mean(-1,keepdims=True)
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-14)


def design(root,i,w):
    if mars:
        _,z,c,d=js.forecast(root,i,w)
        a,b,_=js.describe(c,d,z)
        base=np.column_stack([a,b])
        c,d=c[...,0],d[...,0]
    else:
        z=hexdata(root,i)[0]
        base=baseline(z)
        c=(z[0]@w[0]).T
        d=((z[1:]-z[:1])@w[1]).transpose(0,2,1)
    ok=eligible(z)
    t=np.arange(H)
    win,runner=np.argsort(-c,kind='stable')[:,:2].T
    margin=c[t,win]-c[t,runner]
    amp=np.linalg.norm(d-d.mean(-1,keepdims=True),axis=-1)
    scale=np.column_stack([base,np.broadcast_to(margin,amp.shape),amp])
    u=unit(d)
    frozen=np.broadcast_to(unit(z[1:,:,0]-z[:1,:,0])[:,None],u.shape)
    shift=np.random.default_rng(31000+i).integers(1,u.shape[-1])
    axes=[frozen,np.roll(u,shift,-1),u]
    variants=[base,scale]
    for v in axes:
        cosine=(v[:,t,runner]-v[:,t,win])/np.sqrt(2)
        s=c+amp[...,None]*v
        advantage=s-s[:,t,win,None]
        advantage[:,t,win]=-np.inf
        variants.append(np.column_stack([scale,cosine,advantage.max(-1)]))
    return [x[ok] for x in variants],np.stack(axes,axis=1)[ok]


def predict():
    weights=fit()
    train=[design(old,i,weights[i%3])[0] for i in range(N)]
    y=np.concatenate([truth(old,i)[0] for i in range(N)])
    models=[]
    for block in zip(*train):
        x=np.vstack(block)
        sc=StandardScaler().fit(x)
        clf=LogisticRegression(C=.0002 if mars else 1,max_iter=1000).fit(sc.transform(x),y)
        assert np.array_equal(clf.classes_,np.arange(1,H+2))
        models.append((sc,clf))
    for split,root in [('prior',old),('fresh',new)]:
        start=N if mars or root==old else 0
        rows,axes=zip(*(design(root,i,weights[3]) for i in range(start,start+M)))
        p=np.stack([clf.predict_proba(sc.transform(np.vstack(block)))
                    for block,(sc,clf) in zip(zip(*rows),models)])
        assert np.isfinite(p).all()
        if mars and root==old:
            ref=np.loadtxt(old/'predictions.csv',skiprows=1,delimiter=',')[:,12:]
            print('maximum previous probability difference',abs(ref-p[0]).max())
        np.savez(cache/f'{tag}_{split}.npz',p=p,**{str(i):v for i,v in enumerate(axes)})


if mode=='predict':
    predict()


def score(split,root):
    pack=np.load(cache/f'{tag}_{split}.npz')
    start=N if mars or root==old else 0
    ys,hs,ids,angles=[],[],[],[]
    for j in range(M):
        y,h,u=truth(root,start+j)
        ys.append(y)
        hs.append(h)
        ids.extend([j]*len(y))
        angles.append((pack[str(j)]*u[:,None]).sum(-1))
    y,h,ids,a=np.concatenate(ys),np.concatenate(hs),np.array(ids),np.concatenate(angles)
    event=y<=H
    budget=2389 if mars else len(y)//4
    hits=[]
    for name,p in zip(names,pack['p']):
        assert len(p)==len(y)
        peak=p[:,:H]
        selected=np.zeros(len(y),bool)
        selected[np.argsort(-peak.max(1),kind='stable')[:budget]]=True
        hit=selected&(peak.argmax(1)+1==y)
        hits.append(hit)
        loss=-np.log(p[np.arange(len(y)),y-1]).mean()
        scores.append([split,name,len(y),event.sum(),h.sum(),sum(event&(y>1)),budget,
                       hit.sum(),sum(hit&h),sum(hit&(y>1)),sum(selected&~event),round(loss,7)])
    weights=np.random.default_rng(3112).multinomial(M,np.full(M,1/M),size=3000)
    def paired(v,den):
        totals=lambda x:np.bincount(ids,weights=x,minlength=M)
        lo,hi=np.percentile((weights@totals(v))/(weights@totals(den)),[2.5,97.5])
        return [round(t,6) for t in (sum(v)/sum(den),lo,hi)]
    for name,prev in zip(names[:-1],hits[:-1]):
        intervals.append([split,'hit_recall',name,*paired(hits[-1].astype(int)-prev,event)])
    for k,name in enumerate(names[2:]):
        angles_out.append([split,name,*np.round(a[:,k].mean(0),6)])
        if k<2:
            intervals.append([split,'mean_cosine',name,*paired((a[:,2]-a[:,k]).mean(1),np.ones(len(y)))])


if mode=='score':
    scores,intervals,angles_out=[],[],[]
    score('prior',old)
    score('fresh',new)
    out.mkdir(exist_ok=True,parents=True)
    for suffix,header,rows in [
        ('scores','split,method,eligible,events,recovered,late,budget,hits,recovered_hits,late_hits,no_event_alerts,nll',scores),
        ('paired','split,metric,forecast_minus,delta,lo,hi',intervals),
        ('cosine','split,method,'+','.join('h'+str(i+1) for i in range(H)),angles_out)]:
        with (out/f'{tag}_{suffix}.csv').open('w',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(header.split(','))
            w.writerows(rows)
