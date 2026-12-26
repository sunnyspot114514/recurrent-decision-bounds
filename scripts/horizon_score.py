"""Replay saved event forecasts. Verify accumulated error envelopes when raw records exist."""
from pathlib import Path
import sys,csv
import numpy as np
from horizon_fit import names,N,TOTAL,gain,residual,read,rollout
root=Path(sys.argv[1])
e=np.loadtxt(root/'eligibility.csv',delimiter=',')
ok=e[:,5]==e[:,6]
p=np.loadtxt(root/'previous.csv',delimiter=',',skiprows=1)
f=np.loadtxt(root/'forecasts.csv',delimiter=',',skiprows=1)
assert np.array_equal(p[:,:4],e[ok,:4]) and np.array_equal(f[:,:4],p[:,:4])
raw=np.loadtxt(root/'test.csv',delimiter=',').reshape(-1,6,12,7).transpose(0,2,1,3).reshape(-1,6,7)[ok]
assert (raw[:,:,:4]==p[:,None,:4]).all()
truth=raw[:,:,5]!=raw[:,:,6]
def first(a):
    return np.where(a,np.arange(4,10),10).min(1)
y=first(truth)
active=y!=10
print('events',np.bincount(y)[4:],len(y),active.sum(),flush=True)
ids=p[:,0].astype(int)-N
sample=np.random.default_rng(1701).integers(0,768,(3000,768))
def boot(x,m):
    num=np.bincount(ids[m],weights=x[m],minlength=768)
    den=np.bincount(ids[m],minlength=768)
    return np.percentile(num[sample].sum(1)/den[sample].sum(1),[2.5,97.5])
def prefix(right):
    return np.cumprod(right,axis=1).sum(1)
def curve(h):
    survival=np.array([(h>=i).mean() for i in range(1,7)])
    return [h.mean(),(survival>=.9).sum(),*survival]
q=f[:,4:].reshape(len(f),len(names),12)
event=q[:,:,:6].astype(bool)
critical=q[:,:,6:]
assert np.isfinite(q).all() and (critical>=0).all()
model=np.loadtxt(root/'model_summary.csv',delimiter=',',skiprows=5,usecols=(7,8))
previous=['frozen1','frozen2','frozen2_small','joint1','joint2','block2','clean1','clean2']
methods=dict(zip(previous,p[:,4:12].T))
methods.update({n:first(event[:,j]) for j,n in enumerate(names)})
mode=p[:,12:18].argmax(1)+4
methods['classifier50']=np.where(p[:,-1]<.5,mode,10)
methods['conditional']=mode
methods["never"]=np.full(len(y),10)
order=np.argsort(-p[:,12:18].max(1),kind="stable")
for name in ["segments","step","clean2"]:
    pick=order[:(methods[name]!=10).sum()]
    pred=np.full(len(y),10)
    pred[pick]=mode[pick]
    methods["matched_"+name]=pred
with (root/'scores.csv').open('w') as a,(root/'limits.csv').open('w') as b:
    w=csv.writer(a,lineterminator='\n')
    w.writerow('method,n,events,exact,hit,alerts,tp,fp,fn,seven_accuracy,prefix_mean,h90,s1,s2,s3,s4,s5,s6'.split(','))
    c=csv.writer(b,lineterminator='\n')
    c.writerow('method,kind,radius,mean,h90,s1,s2,s3,s4,s5,s6'.split(','))
    for name,v in methods.items():
        hits=(active&(v==y)).sum()
        flag=v!=10
        h=prefix((y[:,None]<=np.arange(4,10))==(v[:,None]<=np.arange(4,10)))
        tail=[flag.sum(),(active&flag).sum(),(~active&flag).sum(),(active&~flag).sum(),(v==y).mean(),*curve(h)]
        w.writerow([name,len(y),active.sum(),hits,hits/active.sum(),*(tail if name!='conditional' else [None]*len(tail))])
    for j,name in enumerate(names):
        empirical=prefix(event[:,j]==truth)
        c.writerow([name,'observed','',*curve(empirical)])
        levels=[('ball',x) for x in [.001,.01,.05,.1,.25,.5,1]]
        if name=='cal':levels.extend(zip(['ball90','projected90'],model))
        for kind,r in levels:
            h=prefix(critical[:,j]>r)
            c.writerow([name,kind,r,*curve(h)])
with (root/'contrasts.csv').open('w') as a:
    w=csv.writer(a,lineterminator='\n')
    w.writerow('model,reference,metric,delta,low,high'.split(','))
    for n in ['switch','segments','step']:
        for ref in ['pooled','joint1','clean2','conditional','matched_segments']:
            if ref=='matched_segments' and n!='segments':continue
            v,r=methods[n],methods[ref]
            diff=(v==y).astype(float)-(r==y)
            w.writerow([n,ref,'exact_step',diff[active].mean(),*boot(diff,active)])
            if ref!='conditional':
                d=np.where(v==y,6,np.minimum(v,y)-4)-np.where(r==y,6,np.minimum(r,y)-4)
                w.writerow([n,ref,'prefix',d.mean(),*boot(d,ids>=0)])
if (root/'model.npz').exists():
    m=np.load(root/'model.npz')
    W=m['W'];G=m['gains']
    rows=[]
    for i in range(N,TOTAL):
        sq,e0=read(root,i,'early')
        _,z=read(root,i,'test')
        for j,w in enumerate(W):
            path=rollout(e0[0],sq,w)
            err=np.abs(path[:,:,:,0]-z[:,:,:,0]).max((1,2))
            r=residual(w,sq,e0,z)
            bound=[]
            for t in range(6):
                v=np.eye(73)[0];amount=0.
                for k in range(t,-1,-1):
                    amount+=r[k]*np.linalg.norm(v)
                    v=w[k,:73]@v
                bound.append(amount)
            assert (err<=np.array(bound)+1e-8).all()
            mask=ids==i-N
            actual=prefix(event[mask,j]==truth[mask])
            assert (prefix(critical[mask,j]>r.max()+1e-8)<=actual).all()
            rows.append([i,j,r.max(),(err/G[j]).max(),*r,*err,*bound])
    header='board,model_id,max_ball,max_projected,'+','.join(f'{k}{i}' for k in ['residual','error','bound'] for i in range(4,10))
    np.savetxt(root/'errors.csv',rows,delimiter=',',fmt='%.12g',header=header,comments='')
# Exploratory reliability ranking. Select a quarter of rows at each horizon.
g=np.loadtxt(root/'model_summary.csv',delimiter=',',skiprows=3,max_rows=1,usecols=range(1,7))
j=names.index('segments')
with (root/'ranking.csv').open('w') as a:
    w=csv.writer(a,lineterminator='\n')
    w.writerow(['h','rule','selected','correct','survival','first_changes','exact_first'])
    for h in range(1,7):
        right=prefix(event[:,j]==truth)>=h
        for rule,scale in [('all',None),('gap',g),('radius',np.ones(6))]:
            pick=np.arange(len(y))
            if scale is not None:
                key=(critical[:,j,:h]*scale[:h]).min(1)
                pick=np.argsort(-key,kind='stable')[:len(y)//4]
            early=y[pick]<4+h
            w.writerow([h,rule,len(pick),right[pick].sum(),right[pick].mean(),early.sum(),
                        (early&(methods['segments'][pick]==y[pick])).sum()])
