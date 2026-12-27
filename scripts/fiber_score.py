"""Audit paired trials and estimate uncertainty by resampling boards."""
from pathlib import Path
import csv, sys, gzip
import numpy as np
root=Path(sys.argv[1])
def read(name):
    p=root/(name+'.csv')
    with (p.open() if p.exists() else gzip.open(str(p)+'.gz','rt')) as f:
        return list(csv.DictReader(f))
def write(name,header,rows):
    with (root/(name+'.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)
rows=read('trials')
ids=sorted(set(int(x['id']) for x in rows))
assert ids==list(range(2404,2404+len(ids)))
by={}
for x in rows:
    i=int(x['id'])
    k=i,x['method'],float(x['radius']),int(x['sign'])
    assert k not in by
    by[k]=x
    assert int(x['hidden'])==int(x['keep'])*int(x['mid'])
    assert int(x['strict'])==int(x['hidden'])*(float(x['drift'])<=.001)
    assert int(x['mid'])==(float(x['min_mid'])<0)
    assert np.isfinite([float(x['drift']),float(x['min_mid'])]).all()
methods='random current high low current_target endpoint_random endpoint_target corrected'.split()
null={i:int(by[i,'random',.5,1]['nullity']) for i in ids}
ok=[i for i in ids if null[i]>0]
print('boards, eligible, ties',len(ids),len(ok),sum(int(x['tie']) for x in rows))
assert len(rows)==20*len(ids)+12*len(ok)
write('coverage','nullity boards',[(n,list(null.values()).count(n)) for n in sorted(set(null.values()))])
def group(method,r,keys):
    return [by[i,method,r,s] for i in keys for s in (1,-1)]
def measure(g):
    drift=np.array([float(x['drift']) for x in g])
    hidden=np.array([int(x['hidden']) for x in g])
    return [len(g),sum(int(x['keep']) for x in g),sum(hidden),round(np.median(drift),7),
            sum(drift<=.001),*[sum(hidden*(drift<=tol)) for tol in (1e-4,.001,.01)],
            round(np.mean([int(x['extra_calls']) for x in g]),2)]
summary=[]
for r in (.5,1.):
    for method in methods:
        summary.append([r,method]+measure(group(method,r,ok)))
write('summary','radius method trials keep hidden median_drift within_1em3 hidden_1em4 hidden_1em3 hidden_1em2 mean_extra_calls',summary)
rng=np.random.default_rng(99173)
def interval(v):
    v=np.asarray(v)
    boot=v[rng.integers(len(v),size=(3000,len(v)))].mean(1)
    return np.round([np.mean(v),*np.quantile(boot,[.025,.975])],6)
paired=[]
for r in (.5,1.):
    for m in methods[:-1]:
        for field in ['hidden','strict']:
            def outcome(method):
                return np.array([int(x[field]) for x in group(method,r,ok)]).reshape(-1,2).mean(1)
            paired.append([r,m,field,*interval(outcome('corrected')-outcome(m))])
write('paired','radius comparator metric difference lo hi',paired)
curve=read('curve')
assert len(curve)==4*len(ok)
cmap={(int(x['id']),float(x['radius']),float(x['h'])):x for x in curve}
pred=[]
for r in (.5,1.):
    for h in (.05,.1):
        y=[by[i,'corrected',r,-1] for i in ok]
        c=[cmap[i,r,h] for i in ok]
        for split in ['all','within']:
            idx=[j for j,z in enumerate(y) if split=='all' or float(z['drift'])<=.001]
            if not idx: continue
            truth=np.array([int(y[j]['mid']) for j in idx],bool)
            for method in ['linear','straight','curved']:
                z=np.array([float(c[j][method])<0 for j in idx])
                baseline=np.array([float(c[j]['linear'])<0 for j in idx])
                diff=(z==truth).astype(float)-(baseline==truth)
                pred.append([r,h,split,method,len(idx),sum(truth),sum(z&truth),sum(z&~truth),
                             sum(z==truth),*interval(diff)])
write('forecast','radius h subset approximation n flips tp fp correct delta_accuracy lo hi',pred)
print('shared per board excl setup',rows[0]['shared_calls'],'extra total',sum(int(x['extra_calls']) for x in rows))
aux=[]
contrast=[]
for block,filename in [('first','control'),('last','replica')]:
    control=read(filename)
    subset=[i for i in ok if (i<2532 if block=='first' else i>=3044)]
    assert len(control)==4*len(subset)
    for x in control:
        k=int(x['id']),x['method'],float(x['radius']),int(x['sign'])
        assert k not in by and k[1]=='corrected_random'
        assert int(x['strict'])==int(x['hidden'])*(float(x['drift'])<=.001)
        by[k]=x
    for r in (.5,1.):
        for method in ['corrected','corrected_random']:
            g=group(method,r,subset)
            aux.append([block,r,method]+measure(g))
        def strict(method):
            return np.array([int(x['strict']) for x in group(method,r,subset)]).reshape(-1,2).mean(1)
        contrast.append([block,r,len(subset),*interval(strict('corrected')-strict('corrected_random'))])
write('control_summary','block radius method trials keep hidden median_drift within_1em3 hidden_1em4 hidden_1em3 hidden_1em2 mean_extra_calls',aux)
write('control_paired','block radius boards delta lo hi',contrast)
# Check sign-invariant paired counts against the actual Section 14 replay.
old=Path(__file__).resolve().parents[1]/'results'/'crossing'
first=np.loadtxt(old/'eligibility.csv',delimiter=',').reshape(-1,12,7)
rest=np.loadtxt(old/'test.csv',delimiter=',').reshape(-1,6,12,7)
full=np.concatenate([first[:,None],rest],axis=1)
assert (full[:,:,:,:4]==first[:,None,:,:4]).all()
assert (full[:,:,:,4]==np.arange(3,10)[None,:,None]).all()
matched=[]
for j,name in enumerate(['high','low','archived_random']):
    for ri,r in enumerate((.5,1.)):
        cols=slice(4*j+2*ri,4*j+2*ri+2)
        z=full[np.array(ok)-2404,:,cols]
        assert (z[:,:, :,2]==r).all()
        change=z[:,:,:,5]!=z[:,:,:,6]
        kept=~change[:,[0,-1]].any(1)
        hidden=kept&change[:,1:-1].any(1)
        mismatch=-1
        if j<2:
            new=np.array([int(x['hidden']) for x in group(name,r,ok)]).reshape(-1,2)
            mismatch=sum(new.sum(1)!=hidden.sum(1))
        matched.append([r,name,kept.size,kept.sum(),hidden.sum(),mismatch])
write('archive','radius method trials keep hidden boards_different_count',matched)
