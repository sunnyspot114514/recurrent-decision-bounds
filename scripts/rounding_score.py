"""Score strict divergences relative to the unmodified FP32 trajectory."""
from pathlib import Path
import sys,csv
import numpy as np
root=Path(sys.argv[1])
def write(name,header,rows):
    with (root/(name+'.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)
old=Path(__file__).resolve().parents[1]/'results'/'crossing'
reference={}
for path in ['eligibility','test']:
    for row in csv.reader(open(old/(path+'.csv'))):
        i,t,w=map(int,[row[0],row[4],row[5]])
        assert reference.setdefault((i,t),w)==w
def boards(key,count,size):
    for begin in range(2404,2404+count,size):
        with np.load(root/f'{key}_{begin}.npz') as z:
            layout=z['layout']
            idx={tuple(map(int,line)):j for j,line in enumerate(layout)}
            assert len(idx)==len(layout)
            scores=z['scores'].astype(float)
            assert np.isfinite(scores).all()
            assert (z['errors']<=np.exp2(-layout[:,1].astype(float)-1)).all()
            offset=0
            for h,mask in enumerate(z['legal']):
                legal=[a for a in range(64) if int(mask)>>a&1]
                i=begin+h
                logits=scores[:,offset:offset+len(legal)]
                offset+=len(legal)
                clean=logits[[idx[t,0,0] for t in range(3,10)]]
                w=clean.argmax(1)
                assert all(legal[a]==reference[i,k+3] for k,a in enumerate(w))
                def gaps(t,p,m):
                    m=m&((1<<t)-1)
                    y=logits[idx[t,p if m else 0,m]]
                    a=w[t-3]
                    return np.delete(y[a]-y,a)
                base=np.array([gaps(t,0,0) for t in range(3,10)])
                assert (base>0).all()
                yield i,gaps,base
            assert offset==scores.shape[1]
def assess(g,base):
    # g: schedules x steps x rivals
    mid=g[:,1:-1].min((1,2))
    ep=g[:,[0,6]]
    e=base[[0,6]]
    keep=ep.min((1,2))>0
    separate=np.full(len(g),25)
    for b in range(25):
        diff=(np.floor(ep*2**b)!=np.floor(e*2**b)).any((1,2))
        separate[diff & (separate==25)]=b
        assert (diff==(separate<=b)).all()
    return np.stack([mid<0,keep,(mid<0)&keep,separate,(g==0).any((1,2)),
                     (g[:,-1].min(1)<0),abs(ep-e).max((1,2)),mid],1)
bits=[4,6,8,10,12,16,20]
modes=['once3','last_only','late','all']
def select(t,name):
    return dict(once3=4,last_only=1<<(t-1),late=504,all=511)[name]
trials=[]
cache={}
for i,gaps,base in boards('raw',768,64):
    g=np.array([[[gaps(t,p,select(t,name)) for t in range(3,10)] for name in modes] for p in bits])
    a=assess(g.reshape(-1,7,g.shape[-1]),base).reshape(len(bits),4,-1)
    for j,p in enumerate(bits):
        for k,name in enumerate(modes):
            x=a[j,k]
            trials.append([i,p,name,*map(int,x[:6]),*x[6:]])
        if p in (8,12):
            for t in range(3,10):
                # Check additivity of ordered finite changes, not of isolated injections.
                u=np.stack([gaps(t,p,(1<<r)-1) for r in range(t+1)])
                assert np.allclose(np.diff(u,axis=0).sum(0),g[j,3,t-3]-base[t-3],rtol=0,atol=1e-12)
                if i<2468: cache[i,p,t]=u
write('trials','id p mode mid keep hidden separate tie final_loss max_drift min_mid',trials)
summary=[]
counts={}
for p in bits:
    for mode in modes:
        x=np.array([r[3:] for r in trials if r[1]==p and r[2]==mode])
        assert len(x)==768
        counts[p,mode]=x
        summary.append([p,mode,*x[:,:3].sum(0).astype(int),int(x[:,5].sum()),int(x[:,4].sum()),
                        *[int(sum(x[:,2]*(x[:,3]>b))) for b in (0,2,5,8,12)],
                        np.median(x[:,6])])
write('summary','p mode mid keep hidden final_loss ties b0 b2 b5 b8 b12 median_drift',summary)
paired=[]
rng=np.random.default_rng(17277)
for p in bits:
    for mode in modes[:-1]:
        d=(counts[p,'all'][:,2]-counts[p,mode][:,2]).astype(int)
        samples=d[rng.integers(768,size=(3000,768))].mean(1)
        paired.append([p,mode,sum(d>0),sum(d<0),d.mean(),*np.quantile(samples,[.025,.975])])
write('paired','p comparator all_only comparator_only delta lo hi',paired)
# All 512 fixed rounding schedules. Compare isolated-step and pair-interaction models.
mask=np.arange(512)
Z=((mask[:,None]>>np.arange(9))&1).astype(float)
from scipy.optimize import linprog
def relaxed(g,base,b):
    # Convex mixture of observed schedule trajectories. Any dual y is safe
    # for this finite sample if the resulting support bound is below m.
    e=base[[0,6]].ravel()
    E=g[:,[0,6]].reshape(len(g),-1)-e
    l=e-np.floor(e*2**b)*2.**(-b)
    u=2.**(-b)-l
    margins=base[1:6].ravel()
    decline=margins-g[:,1:6].reshape(len(g),-1)
    worst=0.
    for j in np.where(decline.max(0)>margins)[0]:
        # endpoint multiplier = positive minus negative part
        A=np.column_stack([-E,E,-np.ones(len(g))])
        result=linprog(np.r_[u,l,1.],A_ub=A,b_ub=-decline[:,j],method='highs')
        assert result.success
        y=result.x[:len(e)]-result.x[len(e):-1]
        val=(decline[:,j]-E@y).max()+u@y.clip(min=0)+l@(-y).clip(min=0)
        assert abs(val-result.fun)<1e-5
        worst=max(worst,val/margins[j])
    return worst
rel=[]
ex=[]
witness=[]
for i,gaps,base in boards('masks',64,8):
    for p in (8,12):
        allg=[]
        for t in range(3,10):
            u=np.stack([gaps(t,p,m) for m in range(1<<t)])
            assert np.array_equal(cache[i,p,t],u[(1<<np.arange(t+1))-1])
            allg.append(u[mask%len(u)])
        g=np.stack(allg,1)
        a=assess(g,base)
        # First two degrees of the exact Boolean multilinear expansion.
        single=g[1<<np.arange(9)]-base
        first=base+np.einsum('ik,kta->ita',Z,single)
        second=first.copy()
        for j in range(9):
            for k in range(j):
                interaction=g[(1<<j)+(1<<k)]-base-single[j]-single[k]
                second+=(Z[:,j]*Z[:,k])[:,None,None]*interaction
        assert np.max(abs(second[Z.sum(1)<=2]-g[Z.sum(1)<=2]))<1e-10
        valid=Z.sum(1)>=3
        for method,q in [('actual',g),('single',first),('pair',second)]:
            pred=assess(q,base)
            for b in (-1,0,2,5,8):
                true=(a[:,2]>0)&(a[:,3]>b)
                guess=(pred[:,2]>0)&(pred[:,3]>b)
                ex.append([i,p,method,b,int(true.sum()),int(guess.sum()),int(sum(true&guess&valid)),
                           int(sum(guess&~true&valid)),int(sum(true&~guess&valid)),int(sum(true&valid)),
                           int(true[-1]),int(true[4]),int(true.any()),int(guess.any())])
        for b in [0,2,5,6,8]:
            possible=bool(a[:,2].any())
            hit=bool(((a[:,2]>0)&(a[:,3]>b)).any())
            bound=relaxed(g,base,b)
            assert not hit or bound>1-1e-7
            rel.append([i,p,b,int(possible),int(hit),bound,int(bound>1-1e-7)])
        for m in np.flatnonzero(a[:,2]):
            witness.append([i,p,m,int(a[m,3]),a[m,6],a[m,7]])
write('relaxation','id p b winner_only exact active_ratio relaxed_candidate',rel)
write('mask_boards','id p method b true predicted tp fp fn positive all_steps once3 exists predicted_exists',ex)
write('events','id p mask separate max_drift min_mid',witness)
scores=[]
for p in (8,12):
    for b in (-1,0,2,5,8):
        for method in ('actual','single','pair'):
            x=np.array([r[4:] for r in ex if r[1:4]==[p,method,b]])
            assert len(x)==64
            scores.append([p,b,method,*x.sum(0),sum((x[:,-2]==1)&(x[:,-1]==0))])
write('mask_summary','p b method true predicted tp fp fn positive all_steps once3 exists predicted_exists missed_boards',scores)
print(len(trials),'main trials,',len(witness),'strict winner-only schedule events')
