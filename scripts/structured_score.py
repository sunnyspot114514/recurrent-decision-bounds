"""Audit empirical and certified agreement prefixes, with a board-level split."""
import csv,sys,hashlib
from pathlib import Path
import numpy as np
from structured import N,TOTAL,methods,observe,columns,tol
root=Path(sys.argv[1])
def read(name,skip=1):
    return np.loadtxt(root/(name+'.csv'),delimiter=',',skiprows=skip)
for line in (root/'locks.sha256').read_text().splitlines():
    digest,file=line.split()
    assert hashlib.sha256((root/file).read_bytes()).hexdigest()==digest
env=read('envelopes')
q,scale,width=env[:,0],env[:,1:7],env[:,7:]
assert np.allclose(q,np.sort(read('calibration'),axis=0)[364])
if (root/'model.npz').exists():
    w=np.load(root/'model.npz')['W'][-1]
    v=columns(w)
    rows=[]
    for i in range(N,TOTAL):
        _,_,stat,s=observe(root,i,w,v)
        rows.append([i,s,*stat.ravel()])
    head='board,norm_error,'+','.join(f'{m}{t}' for m in methods for t in range(4,10))
    np.savetxt(root/'audit.csv',rows,delimiter=',',header=head,comments='')
a=read('audit')
assert np.array_equal(a[:,0],np.arange(N,TOTAL)) and a[:,1].max()<=tol
print('max spin drift',a[:,1].max())
stat=a[:,2:].reshape(768,-1,6)
coverage=(stat<=q[:,None]*scale).all(2)
e=read('eligibility',0)
ok=e[:,5]==e[:,6]
f=read('locked')
assert np.array_equal(e[ok,:4],f[:,:4])
ids=f[:,0].astype(int)-N
test=read('test',0).reshape(-1,6,12,7)
truth=(test[:,:,:,5]!=test[:,:,:,6]).transpose(0,2,1).reshape(-1,6)[ok]
prev=read('forecasts')
assert np.array_equal(prev[:,:4],f[:,:4]) and np.array_equal(prev[:,52:58],f[:,4:10])
assert np.allclose(prev[:,58:64]*width[0]/q[0],f[:,10:16])
print('shell improved cells',np.sum(f[:,28:]<width[0]-1e-8))
def prefix(bits):
    return np.cumprod(bits,axis=1).sum(1)
def first(bits):
    return np.where(bits,np.arange(4,10),10).min(1)
y=first(truth)
H=[]
with (root/'summary.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow('method,covered_boards,mean_certified,h1,h2,h3,h4,h5,h6,wrong_prefixes,wrong_on_covered,empirical_mean,events,exact,alerts,false_positive'.split(','))
    for j,m in enumerate(methods):
        k=16 if m.startswith('sphere') else 4
        event=f[:,k:k+6].astype(bool)
        D=f[:,k+6:k+12]
        bound=f[:,28:] if m=='shell' else width[j]
        h=prefix(D>bound)
        H.append(h)
        actual=prefix(event==truth)
        fail=h>actual
        assert not (fail&coverage[ids,j]).any()
        pred=first(event)
        writer.writerow([m,coverage[:,j].sum(),h.mean(),*[(h>=t).sum() for t in range(1,7)],fail.sum(),
                         (fail&coverage[ids,j]).sum(),actual.mean(),(y<10).sum(),((pred==y)&(y<10)).sum(),
                         (pred<10).sum(),((pred<10)&(y==10)).sum()])
for i,j in [(1,0),(5,3),(7,6)]:
    assert (H[i]>=H[j]).all()
rng=np.random.default_rng(509318)
sample=rng.integers(0,768,size=(3000,768))
def compare(x,mask):
    num=np.bincount(ids[mask],weights=x[mask],minlength=768)
    den=np.bincount(ids[mask],minlength=768)
    boot=num[sample].sum(1)/den[sample].sum(1)
    return [x[mask].mean(),*np.percentile(boot,[2.5,97.5])]
with (root/'paired.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['method','reference','metric','delta','low','high'])
    for i,j in [(1,0),(5,0),(5,2),(5,3),(5,4),(6,5),(7,6),(7,0)]:
        writer.writerow([methods[i],methods[j],'mean_certified',*compare(H[i]-H[j],ids>=0)])
    x=(first(f[:,16:22])==y).astype(int)-(first(f[:,4:10])==y)
    writer.writerow(['sphere','signed','exact_rate',*compare(x,y<10)])
# Keep cancellation on the same board and time. Maxima may come from different worlds.
with (root/'cancellation.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['step','unsigned_mean','signed_mean','ratio','joint_over_diagonal_variance','median_shell_width'])
    for t in range(6):
        unsigned,signed=stat[:,[3,5],t].mean(0)
        writer.writerow([4+t,unsigned,signed,signed/unsigned,(scale[5,t]/scale[4,t])**2,np.median(f[:,28+t])])
p=read('previous')
assert np.array_equal(p[:,:4],f[:,:4])
order=np.argsort(-p[:,12:18].max(1),kind='stable')
with (root/'budget.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['path','alerts','exact','classifier_exact','classifier_fp','delta','low','high'])
    for name,k in [('linear',4),('sphere',16)]:
        direct=first(f[:,k:k+6])
        n=(direct<10).sum()
        chosen=order[:n]
        cls=np.full(len(y),10)
        cls[chosen]=p[chosen,12:18].argmax(1)+4
        diff=(direct==y).astype(int)-(cls==y)
        writer.writerow([name,n,((direct==y)&(y<10)).sum(),((cls==y)&(y<10)).sum(),
                         ((cls<10)&(y==10)).sum(),*compare(diff,y<10)])
# Distinguish stable predictions from correctly timed changes.
with (root/'selection.csv').open('w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['method','selected','distinct_boards','first_step_changes','selected_steps'])
    for name,h in zip(methods,H):
        sel=h>0
        writer.writerow([name,sel.sum(),len(np.unique(ids[sel])),truth[sel,0].sum(),h.sum()])
# Opposite-bit witnesses in the relaxed directed margin sets, adverse tie limit.
if (root/'model.npz').exists():
    from structured import paths,read as states
    count=0
    for i in range(N,TOTAL):
        sq,e0=states(root,i,'early')
        use=ok.reshape(-1,12)[i-N]
        for k,path in zip([4,16],paths(sq,e0,w)):
            scores=path[...,0]
            pair=np.stack([np.broadcast_to(scores[:,:1],scores[:,1:].shape),scores[:,1:]],axis=2)[:,use]
            deficit=pair.max(-1,keepdims=True)-pair
            info=f[ids==i-N,k:k+12]
            different=info[:,:6].T.astype(bool)
            D=info[:,6:].T
            possible=deficit<=D[...,None,None]*(1-1e-7)
            overlap=(possible[:,:,0]&possible[:,:,1]).any(-1)
            fixed=(possible.sum(-1)==1).all(-1)&overlap
            assert np.where(different,~overlap,fixed)[D>0].all()
            target=deficit.max(2).argmin(-1)
            runners=deficit.argsort(axis=-1)[...,1]
            weak=np.partition(deficit,1,axis=-1)[...,1].argmin(-1)
            choice=np.where(different[...,None],target[...,None],runners)
            promote=(choice[...,None]==np.arange(len(sq)))&(different[...,None]|(weak[...,None]==np.arange(2)))[...,None]
            winner=(pair+promote*(D[...,None,None]*(1+1e-7)+1e-9)).argmax(-1)
            assert ((winner[:,:,0]!=winner[:,:,1])!=different).all()
            count+=different.size
    print('Directed witnesses',count)
