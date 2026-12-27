"""Offline finite-schedule bounds. All comparisons are against the same clean winners."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
root=Path(sys.argv[1])
repo=Path(__file__).resolve().parents[1]/'results'
old=repo/'rounding'
def read(path):
    with path.open() as f: return list(csv.DictReader(f))
def write(name,header,rows):
    with (root/(name+'.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)
previous={(int(z['id']),int(z['p']),int(z['b'])):z for z in read(old/'relaxation.csv')}
ids=np.arange(512)
def load(path):
    with np.load(path) as f:
        assert set(f.files)=={'layout','scores','legal','errors'}
        layout=f['layout']
        assert np.all(f['errors']<=np.exp2(-1.-layout[:,1].astype(float)))
        assert np.isfinite(f['scores']).all()
        return {tuple(row):j for j,row in enumerate(layout)},f['legal'],f['scores'].astype(float)
def blocks(start,path):
    rawidx,rawlegal,raw=load(old/f'raw_{start}.npz')
    for off in range(0,64,8):
        index,legal,z=load(path/f'masks_{start+off}.npz')
        for h,mask in enumerate(legal):
            assert mask==rawlegal[off+h]
            n=int(mask).bit_count()
            k=sum(int(x).bit_count() for x in legal[:h])
            rk=sum(int(x).bit_count() for x in rawlegal[:off+h])
            values=z[:,k:k+n]
            archived=raw[:,rk:rk+n]
            for key,j in rawidx.items():
                if key in index: assert np.array_equal(archived[j],values[index[key]])
            for p in (8,12):
                g=[]
                for t in range(3,10):
                    u=values[[index[t,p if m else 0,m] for m in range(1<<t)]]
                    w=u[0].argmax()
                    g.append(np.delete(u[:,w,None]-u,w,axis=1)[ids%(1<<t)])
                yield start+off+h,p,np.stack(g,axis=1)
def memory(d,g):
    # d[s,j] is signed gap decrease for schedule s and intermediate rival j.
    # The hybrid response adds rounding at k to an actual prefix with a clean suffix.
    upper=[]
    for k in range(9):
        n=1<<k
        inc=d[n:2*n]-d[:n]
        upper.append(inc)
    unsigned=sum(abs(u).max(0) for u in upper)
    bounds=[]
    for length in [0,1,2,4,8]:
        dp=np.zeros_like(d[:1])
        score=np.zeros_like(d)
        for k,u in enumerate(upper):
            states=1<<min(length,k)
            group=u.reshape(states,-1,d.shape[1]).max(1)
            # Appending a bit puts it above the retained low-to-high history.
            dp=np.vstack([dp,dp+group])
            if k>=length:
                dp=dp.reshape(states,2,-1).max(1)
            score+=group[(ids>>max(0,k-length))%states]*((ids>>k)&1)[:,None]
        assert np.min(score-d)>-1e-9
        assert np.allclose(dp.max(0),score.max(0),rtol=0,atol=1e-9)
        bounds.append(score.max(0))
    assert np.allclose(score,d,rtol=0,atol=1e-9)
    a=np.stack([unsigned,*bounds])
    assert np.max(np.diff(a,axis=0))<1e-9
    # Directional cancellation on the full mask, without mixing states.
    path=np.stack([u[-1] for u in upper])
    assert np.allclose(path.sum(0),d[-1],rtol=0,atol=1e-9)
    # Refine L2 using the previous readout at the actual reached state.
    refined=[]
    cells=[]
    for b in [5,8]:
        count=0
        score=np.zeros_like(d)
        for k,u in enumerate(upper):
            n=len(u)
            key=(ids[:n]>>max(0,k-2))[:,None]
            if k>=3:
                key=np.column_stack([key,np.floor(g[:n,k-3]*2**b)])
            _,cls=np.unique(key,axis=0,return_inverse=True)
            cls=cls.ravel()
            count+=int(cls.max()+1)
            table=np.full((cls.max()+1,d.shape[1]),-np.inf)
            np.maximum.at(table,cls,u)
            score+=table[cls[ids%n]]*((ids>>k)&1)[:,None]
        assert np.min(score-d)>-1e-9
        cells.append(count)
        refined.append(score.max(0))
    assert np.max(np.diff(np.stack([a[3],*refined,a[-1]]),axis=0))<1e-9
    return a,abs(path).sum(0),np.stack(refined),cells
def possible(g,lo,hi,m,block):
    # Convex mixtures with a common prefix. Enumerate only rivals that can cross.
    for group in range(1<<block):
        sub=g[group::1<<block]
        d=m-sub[:,1:6].reshape(len(sub),-1)
        active=np.where(d.max(0)>m)[0]
        if not len(active): continue
        ep=sub[:,[0,6]].reshape(len(sub),-1)
        if np.any(ep.min(0)>hi) or np.any(ep.max(0)<lo): continue
        mid=(d>m).any(1)
        if np.any(mid & (ep>=lo).all(1) & (ep<=hi).all(1)): return True
        # For lambda>=0 with sum 1 require lo <= ep.T lambda <= hi.
        for j in active:
            r=linprog(-d[:,j],A_ub=np.vstack([ep.T,-ep.T]),b_ub=np.r_[hi,-lo],
                      A_eq=np.ones((1,len(sub))),b_eq=[1.],method='highs')
            if r.status==2: continue
            assert r.success,r.message
            if -r.fun>m[j]-1e-7: return True
    return False
def exact_search(g,lo,hi):
    # Only query terminal readouts for prefixes that have already diverged.
    alive=np.ones(8,bool)
    hit=np.zeros(8,bool)
    work=0
    for t in range(3,10):
        idx=np.where(alive)[0]
        work+=len(idx)
        val=g[idx,t-3]
        if t in (3,9):
            j=0 if t==3 else len(lo)//2
            alive[idx]=((val>0)&(val>=lo[j:j+val.shape[1]])&(val<hi[j:j+val.shape[1]])).all(1)
        else: hit[idx]|=val.min(1)<0
        if t==8: alive &= hit
        if t<9:
            alive=np.tile(alive,2)
            hit=np.tile(hit,2)
    return alive,work
detail=[]
end=[]
examples=[]
for label,start,path in [('first',2404,old),('last',3108,root)]:
    for i,p,g in blocks(start,path):
        m=g[0,1:6].ravel()
        e=g[0,[0,6]].ravel()
        assert min(m)>0 and min(e)>0
        d=m-g[:,1:6].reshape(512,-1)
        a,total,refined,cells=memory(d,g)
        ratios=(a/m).max(1)
        detail.append([label,i,p,*ratios,(total/m).max(),(d[-1]/m).max(),int((d>m).any(1).sum()),*(refined/m).max(1),*cells])
        ep=g[:,[0,6]].reshape(512,-1)
        for b in (0,2,5,6,8):
            lo=np.floor(e*2**b)/2**b
            hi=lo+2.**(-b)
            ok=((ep>0)&(ep>=lo)&(ep<hi)).all(1)&(d>m).any(1)
            exact,work=exact_search(g,lo,hi)
            assert np.array_equal(exact,ok)
            candidates=[int(possible(g,lo,hi,m,r)) for r in (0,3,6,8)]
            assert all(x>=y for x,y in zip(candidates,candidates[1:]+[int(ok.any())]))
            if label=='first':
                z=previous[i,p,b]
                assert int(z['exact'])==int(ok.any()) and int(z['relaxed_candidate'])==candidates[0]
            end.append([label,i,p,b,*candidates,int(ok.any()),ok.sum(),work])
            for s in ids[ok]:
                examples.append([i,p,b,s,int(np.argmax((g[s,1:6]<0).any(1)))+4])
write('direction','block id p abs signed L1 L2 L4 L8 full_abs full_signed mid_events L2_b5 L2_b8 cells5 cells8',detail)
write('prefix','block id p b global r3 r6 r8 exact hits queries',end)
write('witnesses','id p b mask first_loss',examples)
a1=[];a2=[]
for label in ('first','last'):
    for p in (8,12):
        data=np.array([x[3:] for x in detail if x[0]==label and x[2]==p])
        assert len(data)==64
        a1.append([label,p,*((data[:,:8]>1).sum(0)),int(data[:,8].sum()),*np.round(np.median(data[:,:6],axis=0),5),*(data[:,9:11]>1).sum(0),*np.round(np.median(data[:,9:11],axis=0),5)])
        for b in (0,2,5,6,8):
            data=np.array([x[4:] for x in end if x[0]==label and x[2]==p and x[3]==b])
            assert len(data)==64
            a2.append([label,p,b,*data.sum(0),round(1-data[:,-1].mean()/1016,6)])
write('memory_summary','block p abs signed L1 L2 L4 L8 full_abs full_signed events med_abs med_signed med_L1 med_L2 med_L4 med_L8 L2_b5 L2_b8 med_L2_b5 med_L2_b8',a1)
write('prefix_summary','block p b global r3 r6 r8 exact hits queries saved_fraction',a2)
