"""Cross-head response models. Run fit before generating the test suffix."""
import csv
import sys
from pathlib import Path
import numpy as np
from horizon_fit import fit, read, N, TOTAL, rollout

groups = [0, 1, 1, 2, 2, 2]
root = Path(sys.argv[1])


def write(file, fields, rows):
    with (root / file).open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(fields.split(','))
        w.writerows(rows)


def ridge(G, C):
    return np.linalg.solve(G+.01*np.diag(np.maximum(G.diagonal(), 1e-6)), C)


def products(A):
    P = np.eye(73)
    path = []
    for J in A:
        P = P @ J
        path.append(P)
    return np.stack(path)


def learn():
    W = fit(root)[2]
    G, C = np.zeros((2, 3, 72, 72))
    for i in range(N):
        _, e = read(root, i, 'early')
        _, z = read(root, i, 'train')
        x = np.concatenate([e, z])
        d = (x[:, 1:, :, 1:] - x[:, :1, :, 1:]).reshape(7, -1, 72)
        for t, g in enumerate(groups):
            G[g] += d[t].T @ d[t]
            C[g] += d[t].T @ d[t+1]
    dense = np.stack([ridge(g, c) for g, c in zip(G, C)])
    block, rot, opened = np.zeros((3, 3, 72, 72))
    for g in range(3):
        for h in range(24):
            s = slice(3*h, 3*h+3)
            gram, cross = G[g,s,s], C[g,s,s]
            block[g,s,s] = ridge(gram, cross)
            u, _, v = np.linalg.svd(cross)
            u[:, -1] *= np.sign(np.linalg.det(u @ v))
            R = u @ v
            rot[g,s,s] = R
            opened[g,s,s] = R * np.clip((R*cross).sum()/gram.trace(), 0, 1)
    u, gain, v = np.linalg.svd(dense)
    capped = (u * np.minimum(gain, 1)[:, None, :]) @ v
    assert np.linalg.norm(capped, 2, axis=(1,2)).max() < 1+1e-10
    same = np.arange(72)[:,None]//3 == np.arange(72)[None,:]//3
    write('gain.csv', 'segment,max_gain,above_one,cross_energy_fraction',
          [(g, gain[g,0], (gain[g]>1).sum(), (D[~same]**2).sum()/(D**2).sum())
           for g,D in enumerate(dense)])
    A = {'segments': W[:,:73].copy()}
    for name, D in [('rotation',rot), ('open',opened), ('block',block),
                    ('capped',capped), ('dense',dense)]:
        J = np.zeros_like(A['segments'])
        J[:,:,0] = W[:,:73,0]
        J[:,1:,1:] = D[groups]
        A[name] = J
    # Row convention. Only alter spin coordinates after each transition.
    # Leave final transition alone since no decision follows it.
    for name in ['null', 'keep1', 'damp1', 'uniform']:
        J = A['dense'].copy()
        for t in range(5):
            F = products(A['dense'][t+1:])[:,1:,0]
            _, s, V = np.linalg.svd(F, full_matrices=False)
            Q = V[s > 1e-12] if name=='null' else V[:1]
            P = Q.T @ Q
            B = {'null': np.eye(72)-P, 'keep1': np.eye(72)-P,
                 'damp1': P, 'uniform': np.eye(72)}[name]
            J[t,1:,1:] = J[t,1:,1:] @ (np.eye(72)-.25*B)
        A[name] = J
    T = np.stack([products(J) for J in A.values()])
    err = np.max(abs(products(A['null'])[:,:,0]-products(A['dense'])[:,:,0]))
    assert err < 1e-10
    print('max score map drift',err)
    np.savez(root/'operators.npz', T=T, W=W, names=list(A))
    forecast(T,W,list(A))


def forecast(T,W,names):
    data = []
    for i in range(N,TOTAL):
        sq,e = read(root,i,'early')
        x = e[0]
        ok = x[1:,:,0].argmax(1)==x[0,:,0].argmax()
        d = (x[1:]-x[:1])[ok]
        c = rollout(x[:1],sq,W)[:,0,:,0]
        top = c.argmax(1)
        v = T[:,:,:,0]
        def gaps(a):
            r = np.einsum('ijk,mtk->mitj',a,v,optimize=True)+c
            lead = np.take_along_axis(r,top[None,None,:,None],axis=-1)[...,0]
            return np.where(np.arange(len(sq))==top[:,None],-np.inf,r).max(-1)-lead
        g = gaps(d)
        time = np.where(g>0,np.arange(4,10),10).min(2)
        q = gaps((np.floor(d*256)+.5)/256)
        tq = np.where(q>0,np.arange(4,10),10).min(2)
        cert = ((abs(q)>np.abs(v).sum(-1)[:,None,:]/256) |
                (np.arange(4,10)>tq[...,None])).all(2)
        assert (time[cert]==tq[cert]).all()
        data.append(np.column_stack([np.full(sum(ok),i),np.where(ok)[0],
                        time.T,g.max(2).T,cert.T]))
    np.save(root/'locked.npy',np.vstack(data))


if __name__=='__main__' and sys.argv[2]=='fit':
    learn()


def score():
    data = np.load(root/'locked.npy')
    pack = np.load(root/'operators.npz')
    T,names = pack['T'],list(pack['names'])
    n = len(names)
    ids,j = data[:,:2].astype(int).T
    time,rank,cert = np.split(data[:,2:],3,axis=1)
    first = dict(zip(names,time.astype(int).T))
    assert np.array_equal(first['dense'],first['null'])
    base = np.loadtxt(root/'predictions.csv',delimiter=',',skiprows=1)
    e = np.loadtxt(root/'early.csv',delimiter=',',usecols=range(7))[-9216:]
    ok = e[:,5]==e[:,6]
    assert np.array_equal(np.flatnonzero(ok),12*(ids-N)+j)
    assert np.array_equal(base[:,:4],e[ok,:4])
    raw = np.loadtxt(root/'test.csv',delimiter=',').reshape(-1,6,12,7)
    raw = raw.transpose(0,2,1,3).reshape(-1,6,7)[ok]
    assert (raw[:,:,:4]==base[:,None,:4]).all()
    y = np.where(raw[:,:,5]!=raw[:,:,6],np.arange(4,10),10).min(1)
    growth = np.zeros((6,4),dtype=int)
    spin = np.zeros(n)
    margin = np.zeros(n)
    for i in range(N,TOTAL):
        sq,e0 = read(root,i,'early')
        sq1,z = read(root,i,'test')
        assert np.array_equal(sq,sq1)
        k = j[ids==i]+1
        d = e0[0,k]-e0[0,:1]
        pred = (d.reshape(-1,73)@T.reshape(-1,73,73)).reshape(n,6,*d.shape)
        target = z[:,k]-z[:,:1]
        for m,a in enumerate([target,pred[names.index('dense')],pred[names.index('capped')]]):
            power = (np.concatenate([d[None],a])[...,1:]**2).sum((2,3))
            growth[:,m] += (np.diff(power,axis=0)>1e-10).sum(1)
        growth[:,3] += len(k)
        err = pred-target[None]
        spin += (err[...,1:]**2).sum((1,2,3,4))
        # True clean top two used solely for scoring the gap response.
        two = np.argsort(-z[:,0,:,0],axis=1,kind='stable')[:,:2]
        gap = np.take_along_axis(err[...,0],two[None,:,None,:],axis=-1)
        margin += (np.diff(gap,axis=-1)**2).sum((1,2,3))
        true = z[:,:,:,0].argmax(2)
        assert np.array_equal(y[ids==i],np.where(true[:,k]!=true[:,:1],
                              np.arange(4,10)[:,None],10).min(0))
    assert growth[:,2].sum()==0
    write('growth.csv','step,true_growth,dense_growth,capped_growth,trials',
          [[t+4,*v] for t,v in enumerate(growth)])
    print('eligible/events',len(y),sum(y<10))
    mode = 4+base[:,12:18].argmax(1)
    first['classifier'] = mode
    rank = np.column_stack([rank,base[:,12:18].max(1)])
    budget = 2389
    rows,hit,fp = [],{},{}
    for m,name in enumerate(names+['classifier']):
        z = first[name]
        order = np.argsort(-rank[:,m],kind='stable')
        ix = order[:budget]
        assert (z[ix]<10).all()
        keep = np.zeros(len(y),bool)
        keep[ix] = True
        hit[name] = keep & (y==z)
        fp[name] = keep & (y==10)
        native = z if m<n else np.where(base[:,-1]<.5,z,10)
        details = [spin[m]/spin[0],margin[m]/margin[0],int(cert[:,m].sum()),
                   int(cert[:,m]@(native==y))] if m<n else ['']*4
        rows.append([name,sum(native<10),sum((native==y)&(y<10)),sum((native<10)&(y==10)),
                     budget,sum(hit[name]),sum(fp[name]),*details])
    for name,col in [('joint2',8),('frozen2',5)]:
        z=base[:,col]
        rows.append([name,sum(z<10),sum((z==y)&(y<10)),sum((z<10)&(y==10))]+['']*7)
    write('scores.csv','method,alerts,hits,fp,budget,matched_hits,matched_fp,spin_sse_ratio,gap_sse_ratio,cert8,cert8_correct',rows)
    draws = np.random.default_rng(1701).integers(0,768,(3000,768))
    def bootstrap(x):
        return np.bincount(ids-N,weights=x,minlength=768)[draws].sum(1)
    contrasts = []
    for a,b in [('dense','block'),('dense','capped'),('dense','open'),('dense','segments'),
                ('null','dense'),('keep1','dense'),('damp1','dense'),('uniform','dense'),
                ('keep1','damp1'),('classifier','dense')]:
        diff = hit[a].astype(int)-hit[b]
        lo,hi = np.percentile(100*bootstrap(diff)/bootstrap(y<10),[2.5,97.5])
        contrasts.append([a,b,diff.sum(),100*diff.sum()/sum(y<10),lo,hi])
    write('paired.csv','a,b,delta_hits,delta_pp,lo,hi',contrasts)
    write('counts.csv','boards,eligible,events,steps4,steps5,steps6,steps7,steps8,steps9,none',
          [[TOTAL-N,len(y),sum(y<10),*np.bincount(y,minlength=11)[4:]]])
    write('boards.csv','board,eligible,events,'+','.join(names+['classifier']),
          ([i,sum(ids==i),sum((ids==i)&(y<10)),*[sum(h[ids==i]) for h in hit.values()]]
           for i in range(N,TOTAL)))


if __name__=='__main__' and sys.argv[2]=='score':
    score()
