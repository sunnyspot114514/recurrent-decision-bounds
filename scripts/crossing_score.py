"""Audit discrete crossing radii and compare timing rules on identical interventions."""
import csv,sys,hashlib
from pathlib import Path
import numpy as np
from crossing_signal import signal
from joint_states import N,TOTAL,read
root=Path(sys.argv[1])
def load(name,skip=1):
    return np.loadtxt(root/(name+'.csv'),delimiter=',',skiprows=skip)
def table(name,header,rows):
    with (root/(name+'.csv')).open('w') as out:
        w=csv.writer(out,lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(rows)
for line in (root/'locks.sha256').read_text().splitlines():
    digest,file=line.split()
    assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest
x,p,h=map(load,['locked','predictions','forecasts'])
e=load('eligibility',0)
ok=e[:,5]==e[:,6]
for z in (p,h,x):
    assert np.array_equal(z[:,:4],e[ok,:4])
ids=x[:,0].astype(int)-N
t=load('test',0).reshape(-1,6,12,7).transpose(0,2,1,3).reshape(-1,6,7)
assert (t[:,:,:4]==e[:,None,:4]).all() and (t[:,:,4]==np.arange(4,10)).all()
if (root/'test_2404.bin').exists():
    real=np.vstack([signal(read(root,i,'test')[1][...,0]) for i in range(N,TOTAL)])
    np.savetxt(root/'actual.csv',real,delimiter=',',header='g4,g5,g6,g7,g8,g9',comments='')
real=load('actual')
assert ((real==0)|((real<0)==(t[:,:,5]!=t[:,:,6]))).all()
def first(bits):
    return np.where(bits,np.arange(4,10),10).min(1)
y=first(t[ok,:,5]!=t[ok,:,6])
active=y<10
g={'joint':x[:,5:11],'quadratic':x[:,11:17],'sphere':x[:,-6:]}
assert (x[:,4]>=0).all()
assert np.array_equal(first(g['joint']<0),p[:,7])
assert np.array_equal(first(g['quadratic']<0),p[:,11])
print('eligible, first counts, ties',len(y),np.bincount(y)[4:],(real==0).sum())
prob={'base':p[:,12:19],**{key:x[:,17+7*i:24+7*i] for i,key in enumerate(['margin','speed','curvature'])}}
def select(pr,n):
    assert np.allclose(pr.sum(1),1)
    idx=np.argsort(-pr[:,:6].max(1),kind='stable')[:n]
    v=np.full(len(y),10)
    v[idx]=4+pr[idx,:6].argmax(1)
    return v
d={key:first(a<0) for key,a in g.items()}
d.update({k:first(h[:,4+j*12:10+j*12]) for j,k in enumerate(['pooled','switch','segments','step','linear_cal'])})
d.update({'frozen2':p[:,5],'joint2':p[:,8]})
rows=[]
def score(name,v):
    alert=v<10
    both=alert&active
    hits=active&(y==v)
    rows.append([name,len(y),active.sum(),alert.sum(),hits.sum(),hits.sum()/active.sum(),
                 (both&(abs(v-y)<=1)).sum(),(alert&~active).sum(),(active&~alert).sum(),(v==y).mean()])
for key,v in d.items():
    score(key,v)
budget=len(y)//3
for key,pr in prob.items():
    d[key]=select(pr,budget)
    score(key,d[key])
    score(key+'_all',select(pr,len(y)))
for key in g:
    score('base_at_'+key,select(prob['base'],(d[key]<10).sum()))
table('scores','method,n,events,alerts,exact,rate,within_one,fp,fn,seven_accuracy',rows)
sample=np.random.default_rng(800722).integers(0,768,size=(3000,768))
def paired(a,b):
    delta=(a==y).astype(int)-(b==y)
    den=np.bincount(ids[active],minlength=768)
    num=np.bincount(ids[active],weights=delta[active],minlength=768)
    boot=num[sample].sum(1)/den[sample].sum(1)
    return [delta[active].mean(),*np.percentile(boot,[2.5,97.5])]
table('paired','method,reference,delta,low,high',[[a,b,*paired(d[a],d[b])] for a,b in
      [('speed','base'),('margin','base'),('speed','margin'),('curvature','speed'),('curvature','base'),('sphere','linear_cal')]])
# Exact and discrete Taylor radii for +/- k steps. No test labels used in the radii.
rows=[];strata=[];controlled=[];witnesses=0
for name,z in g.items():
    nominal=d[name]
    idx=np.flatnonzero(nominal<10)
    path=np.column_stack([x[:,4],z])[idx]
    j=nominal[idx]-3
    r=np.arange(len(j))
    speed=path[r,j-1]-path[r,j]
    K=np.abs(np.diff(path,n=2,axis=1)).max(1)
    err=np.abs(real[ok][idx]-z[idx]).max(1)
    actual=y[idx]
    for k in (0,1,2):
        lo=np.maximum(1,j-k)
        hi=np.minimum(6,j+k)
        steps=np.arange(1,7)
        left=steps<lo[:,None]
        before=np.where(left,path[:,1:],np.inf).min(1)
        after=np.where(steps<=hi[:,None],-path[:,1:],-np.inf).max(1)
        radius=np.minimum(before,after)
        # Left lower bounds and right upper bounds from slope and second differences.
        m=j[:,None]-1-steps
        lower=path[r,j-1,None]+m*speed[:,None]-K[:,None]*m*(m+1)/2
        n=steps-j[:,None]
        neg_lower=-path[r,j,None]+n*speed[:,None]-K[:,None]*n*(n+1)/2
        pre=np.where(left,lower,np.inf).min(1)
        post=np.where((n>=0)&(steps<=hi[:,None]),neg_lower,-np.inf).max(1)
        coarse=np.maximum(0,np.minimum(pre,post))
        assert (coarse<=radius+1e-8).all()
        # Adversarially move every future value down or up to force early or late failure.
        for side in (-1,1):
            outside=path[:,1:]+side*(radius[:,None]+1e-8)
            first_out=first(outside<0)
            if side<0:
                assert (first_out[before<=after]<lo[before<=after]+3).all()
            else:
                assert (first_out[after<=before]>hi[after<=before]+3).all()
            first_in=first(path[:,1:]+side*(radius[:,None]*(1-1e-7))<0)
            assert ((radius==0)|((first_in>=lo+3)&(first_in<=hi+3))).all()
        witnesses+=len(idx)
        good=(actual<10)&(abs(actual-nominal[idx])<=k)
        assert (good|(err>=radius-1e-10)).all()
        rows.append([name,k,len(idx),good.sum(),np.median(radius),np.median(coarse),
                     (err<radius).sum(),(err<coarse).sum(),(radius>.1).sum(),(coarse>.1).sum()])
        if k==0:
            for metric,values in [('speed',speed),('bend',K),('radius',radius)]:
                # Keep equal weights for predicted steps in both quartiles.
                den=np.zeros(768)
                num=np.zeros(768)
                for step in range(1,7):
                    group=np.flatnonzero(j==step)
                    order=group[np.argsort(values[group],kind='stable')]
                    count=len(group)//4
                    if not count:continue
                    low,high=order[:count],order[-count:]
                    for sel,sign in [(low,-1),(high,1)]:
                        num+=np.bincount(ids[idx[sel]],weights=sign*good[sel].astype(int),minlength=768)
                        den+=.5*np.bincount(ids[idx[sel]],minlength=768)
                boot=num[sample].sum(1)/den[sample].sum(1)
                controlled.append([name,metric,int(den.sum()),num.sum()/den.sum(),*np.percentile(boot,[2.5,97.5])])
                for part,sel in enumerate(np.array_split(np.argsort(values,kind='stable'),4)):
                    strata.append([name,metric,part+1,len(sel),values[sel].mean(),good[sel].sum(),
                                   good[sel].mean(),(actual[sel]<10).sum(),(nominal[idx][sel]==4).sum()])
print('crossing radius witnesses',witnesses)
table('controlled','path,metric,per_group,delta,low,high',controlled)
table('radii','path,k,alerts,within,median_radius,median_taylor,observed_inside,observed_taylor,hypothetical_01,taylor_01',rows)
table('strata','path,metric,quartile,n,mean,exact,precision,events,predicted_step4',strata)
# Simultaneous error envelope for the sphere model on all 12 probes per board.
cal=load('calibration').max(1)
assert len(cal)==404
rows=[]
for level in [.9,.95]:
    b=np.sort(cal)[int(np.ceil(level*405))-1]
    z=g['sphere']
    lower=first(z<=b)
    upper=first(z< -b)
    error=np.abs(real[ok]-z).max(1)
    inside=(lower<=y)&(y<=upper)
    assert (inside|(error>b)).all()
    bad=len(np.unique(ids[error>b]))
    rows.append([level,b,768-bad,inside.sum(),inside[active].sum(),(upper<10).sum(),
                 (lower==upper).sum(),((lower==4)&(upper==10)).sum(),(upper-lower).mean()])
table('intervals','level,radius,boards_covered,inside,events_inside,forced_event,point,full,mean_span',rows)
