"""Finite-window compression of a fitted response at a single observation cut."""
import csv
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

src, tag, dst = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True)
mars = tag == 'mars'
if mars:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
    from joint_states import read, N, TOTAL
    H, D = 6, 73
else:
    file = src / (tag+'.bin')
    shape = tuple(np.fromfile(file, '<i4', count=5))
    data = np.memmap(file, dtype='<f4', mode='r', offset=20, shape=shape)
    TOTAL, length, _, _, D = shape
    N, H = TOTAL//2, length-2


def table(key, header, rows):
    with (dst/(tag+'_'+key+'.csv')).open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(rows)


def board(i, cut=False):
    if mars:
        sq,x = read(src,i,'early')
        if not cut:
            s,y = read(src,i,'train' if i<N else 'test')
            assert np.array_equal(s,sq)
            x = np.concatenate([x,y])
    else:
        x = data[i, 1:2 if cut else length].astype(float)
        x[...,0] -= x[...,0].mean(-1,keepdims=True)
    assert np.isfinite(x).all()
    top = x[0,:,:,0].argmax(1)
    return x[:,np.r_[True,top[1:]==top[0]]]


def labels(x):
    top = x[1:,:,:,0].argmax(-1)
    mask = top[:,1:]!=top[:,:1]
    first = np.where(mask,np.arange(1,H+1)[:,None],H+1).min(0)
    return first, (first<=H) & ~mask[-1]


def features(x):
    z=x[0,:,:,0]
    top=z[0].argmax()
    gaps=z[:,top,None]-z
    diff=gaps[1:]-gaps[:1]
    rank=np.argsort(gaps[0])[1]
    gaps[:,top]=np.inf
    return np.column_stack([np.full(len(z)-1,gaps[0,rank]),gaps[1:].min(1),
                            diff[:,rank],abs(diff).max(1),diff.std(1),
                            np.linalg.norm(x[0,1:,:,1:]-x[0,:1,:,1:],axis=(1,2))])


def ridge(g,b):
    return np.linalg.solve(g+.01*np.diag(np.maximum(g.diagonal(),1e-10)),b)


def train():
    G,B,P,L = np.zeros((4,D,D))
    F,U = np.zeros((2,D,H))
    feats,truth=[],[]
    for i in range(N):
        x=board(i)
        c=x[:,0]
        L+=c[0].T@c[0]
        U+=c[0].T@c[1:,:,0].T
        if x.shape[1]==1:
            continue
        d=(x[:,1:]-x[:,:1]).reshape(H+1,-1,D)
        P+=d[0].T@d[0]
        F+=d[0].T@d[1:,:,0].T
        a,b=d[:-1].reshape(-1,D),d[1:].reshape(-1,D)
        G+=a.T@a
        B+=a.T@b
        feats.append(features(x))
        truth.append(labels(x)[0])
    z=np.vstack(feats)
    scale=StandardScaler().fit(z)
    logit=LogisticRegression(C=1,max_iter=1000).fit(scale.transform(z),np.concatenate(truth))
    # Standardized pooled transition coordinates, normalized to unit cut energy.
    s=np.sqrt(np.maximum(G.diagonal()/G[0,0],1e-14))
    raw=ridge(G,B)
    A=raw*s[:,None]/s[None,:]
    assert np.allclose((a/s)@A, (a@raw)/s, atol=1e-10)
    direct=ridge(P,F)*s[:,None]
    P=P/s[:,None]/s[None,:]
    P/=np.trace(P)
    return A,P,ridge(L,U),direct,s,scale,logit


def models(A,P):
    # Row states. O has one column per future score.
    rho=max(abs(np.linalg.eigvals(A)))
    powers=np.stack([np.linalg.matrix_power(A,t) for t in range(1,H+1)])
    O=powers[:,:,0].T
    val,V=np.linalg.eigh(P)
    R=V*np.sqrt(np.maximum(val,0))
    U,h,Z=np.linalg.svd(R.T@O,full_matrices=False)
    Q=np.linalg.svd(O,full_matrices=False)[0]
    methods={'full':O}
    errors=[]
    for k in sorted(set([1,2,H])):
        J=Z[:k]
        for name,M in [('pca', V[:,-k:]@(V[:,-k:].T@O)),
                       ('obs', Q[:,:k]@(Q[:,:k].T@O)),
                       ('bal', (O@J.T)@J)]:
            methods[name+str(k)]=M
            err=np.linalg.norm(R.T@(O-M),'fro')**2
            opt=sum(h[k:]**2)
            assert err+1e-10>=opt
            if name=='bal': assert abs(err-opt)<1e-10
            errors.append([name,k,err/sum(h*h),opt/sum(h*h)])
    assert np.allclose(methods['bal'+str(H)], O,atol=1e-10)
    table('tails','method,rank,relative_train_loss,optimal_tail',errors)
    rows=[]
    for t,M in enumerate(powers,1):
        gain=np.linalg.norm(M,2)
        rows.append([t,rho,rho**t,gain,np.linalg.norm(M[:,0]),np.linalg.norm(R.T@M[:,0]),
                     h[t-1],np.linalg.norm(A.T@A-A@A.T,'fro')])
    table('gain','future_step,rho,rho_power,state_gain,score_gain,reachable_score_gain,hankel_sv,commutator',rows)
    # Real normal comparison with the same eigenvalues in a real Schur frame.
    from scipy.linalg import schur
    T,Z=schur(A,output='real')
    Rn=np.diag(T.diagonal())
    j=0
    while j<D-1:
        if T[j+1,j]!=0:
            b=np.copysign(np.sqrt(-T[j,j+1]*T[j+1,j]),T[j,j+1])
            Rn[j,j+1],Rn[j+1,j]=b,-b
            j+=2
        else: j+=1
    An=Z@Rn@Z.T
    assert np.allclose(An.T@An,An@An.T)
    assert np.allclose(np.linalg.norm(An,2),rho)
    methods['normal']=np.stack([np.linalg.matrix_power(An,t)[:,0] for t in range(1,H+1)],axis=1)
    return methods


def predict():
    A,P,W,direct,s,scale,logit=train()
    M=models(A,P)
    M['direct']=direct
    names=list(M)+['logit']
    out,err=[],[]
    for i in range(N,TOTAL):
        x=board(i,True)
        if x.shape[1]==1: continue
        c=x[0,0]@W
        winner=c.argmax(0)
        d=(x[0,1:]-x[0,:1])/s
        # Error bound for pairwise gaps in the full fitted model.
        f=np.arange(H)
        dist=np.linalg.norm(d[:,:,None,:]-d[:,None,winner,:],axis=-1)
        out_i=[]
        for name,V in M.items():
            y=c+d@V
            gap=y-y[:,winner,f][:,None,:]
            gap[:,winner,f]=-np.inf
            risk=gap.max(1)
            t=np.where(risk>0,f+1,H+1).min(1)
            called=np.where(t<=H,t,risk.argmax(1)+1)
            bound=dist*np.linalg.norm(M['full']-V,axis=0)
            safe=(gap+bound).max(1)<0
            flip=(gap-bound).max(1)>0
            cert=(safe | flip | (f+1>t[:,None])).all(1)
            if name=='full': base=t
            if name!='direct': assert np.all(t[cert]==base[cert])
            out_i.append(np.stack([risk.max(1),called,t,cert],axis=1))
        p=np.zeros((len(d),H+1))
        p[:,logit.classes_-1]=logit.predict_proba(scale.transform(features(x)))
        out_i.append(np.stack([p[:,:H].max(1),1+p[:,:H].argmax(1),1+p.argmax(1),np.zeros(len(d))],1))
        out.append(np.stack(out_i,axis=1))
    np.savez(dst/(tag+'.npz'),pred=np.vstack(out),names=names,s=s,mat=np.stack(list(M.values())))


if __name__=='__main__' and sys.argv[4]=='predict':
    predict()


def score():
    pack=np.load(dst/(tag+'.npz'))
    pred,names,mat,s=map(pack.get,['pred','names','mat','s'])
    y,hidden,boards=[],[],[]
    err=np.zeros((len(mat),2))
    denom=0.
    for i in range(N,TOTAL):
        x=board(i)
        if x.shape[1]==1: continue
        t,h=labels(x)
        y.extend(t)
        hidden.extend(h)
        boards.extend([i-N]*len(t))
        d=(x[0,1:]-x[0,:1])/s
        target=(x[1:,1:,:,0]-x[1:,:1,:,0]).transpose(1,2,0)
        # Remove the score shift common to all moves.
        d-=d.mean(1,keepdims=True)
        forecast=d.reshape(-1,D)@mat
        err[:,0]+=((forecast-forecast[:1])**2).sum((1,2))
        err[:,1]+=((forecast-target.reshape(-1,H))**2).sum((1,2))
        denom+=(target**2).sum()
    y,hidden,boards=map(np.asarray,(y,hidden,boards))
    assert len(y)==len(pred) and np.isfinite(pred).all()
    event=y<=H
    budget=2389 if mars else len(y)//4
    rows,hits=[],{}
    for j,name in enumerate(names):
        risk,call,native,cert=pred[:,j].T
        picked=np.zeros(len(y),bool)
        picked[np.argsort(-risk,kind='stable')[:budget]]=True
        hit=picked & (call==y)
        hits[name]=hit
        loss=[err[j,0]/denom,err[j,1]/denom] if j<len(mat) else ['','']
        rows.append([name,len(y),event.sum(),hidden.sum(),budget,hit.sum(),
                     sum(picked & ~event),sum(hit & hidden),sum(hit & (y>1)),
                     sum(native!=pred[:,0,2]),int(cert.sum()) if name!='logit' else '',*loss])
    table('scores','method,eligible,events,recovered,budget,hits,false,recovered_hits,after_first_tick,disagreements,certified,compression_sse_over_energy,true_sse_over_energy',rows)
    def by(x):
        return np.bincount(boards,weights=x,minlength=TOTAL-N).astype(int)
    cols=[by(event),by(hidden),*[by(v) for v in hits.values()]]
    table('boards','index,events,recovered,'+','.join(names),zip(range(N,TOTAL),*cols))
    draws=np.random.default_rng(1458).integers(0,TOTAL-N,(3000,TOTAL-N))
    div=by(event)[draws].sum(1)
    rows=[]
    for a,b in [('bal1','pca1'),('bal1','obs1'),('bal1','full'),('bal2','full'),
                ('full','normal'),('full','direct'),('full','logit')]:
        d=by(hits[a].astype(int)-hits[b])
        ci=np.percentile(100*d[draws].sum(1)/div,[2.5,97.5])
        rows.append([a,b,d.sum(),100*d.sum()/event.sum(),*ci])
    table('pairs','a,b,delta,pp,lo,hi',rows)


if __name__=='__main__' and sys.argv[4]=='score':
    score()
