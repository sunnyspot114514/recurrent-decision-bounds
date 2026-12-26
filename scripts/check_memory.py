"""Replay checkpoints, check noise corners and test a fixed error budget."""
import csv,json
from itertools import product
from pathlib import Path
from train_memory import np,forward,Y,I,J,K

out=Path(__file__).resolve().parents[1]/'results/memory'
eps=1/1024

def verify(E,W,g):
    # Exhaust all 256 extreme sign histories at delay four.
    h=E[None,:,:]
    for _ in range(4):
        h=np.concatenate([forward(h,W,1,g,eps*np.array(s))
                          for s in product((-1,1),repeat=2)])
    for sign,fn in [(-1,np.min),(1,np.max)]:
        np.testing.assert_allclose(fn(h,axis=0),forward(E,W,4,g,sign*eps),atol=1e-14,rtol=0)

def decode(lo,hi):
    for axis in (0,1):
        y=Y[:,axis]
        upper=np.array([hi[y==i,axis].max() for i in range(3)])
        lower=np.array([lo[y==i,axis].min() for i in range(1,4)])
        if np.any(upper>=lower):return False
        thresholds=(lower+upper)/2
        for h in (lo,hi):
            assert np.array_equal(np.searchsorted(thresholds,h[:,axis]),y)
    return True

def audit(model):
    E,W=np.array(model['E']),np.array(model['W'])
    g,r=model['g'],model['rho']
    assert W.min()>=0 and abs(E).max()<=1 and (1-g)+g*W.sum(1).max()<=r+1e-14
    verify(E,W,g)
    lo=hi=E
    acc=0
    first=None
    n=0
    safe=[]
    while acc<1/3:
        n+=1
        acc=(acc+eps)/r
        lo=forward(lo,W,1,g,-eps)
        hi=forward(hi,W,1,g,eps)
        ok=decode(lo,hi)
        assert ok==bool((lo[J,K]>hi[I,K]).all())
        if ok:safe.append(n)
        elif first is None:first=n
    assert safe==list(range(1,first)) and first<=n
    # Diagonal updates make all points of each reachable rectangle attainable.
    assert W[0,1]==W[1,0]==0
    lo,hi=[forward(E,W,first,g,sign*eps) for sign in (-1,1)]
    overlap=np.minimum(hi[:,None,:],hi[None,:,:])-np.maximum(lo[:,None,:],lo[None,:,:])
    i,j=np.argwhere(np.triu(overlap.min(axis=2)>1e-10,1))[0]
    assert i!=j
    return dict(cue_a=i,cue_b=j,min_overlap=overlap[i,j].min(),cell=model['cell'],rho=r,seed=model['seed'],eps=eps,
                last_pass=first-1,first_fail=first,optimal_last=n-1)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    models=json.loads((out/'weights.json').read_text())
    data=[audit(m) for m in models if m['kind']=='trained']
    assert len(data)==30
    for r,c in product((.9,.95,.99),('tanh','leaky')):
        s=[d for d in data if d['rho']==r and d['cell']==c]
        print(r,c,s[0]['optimal_last'],[d['last_pass'] for d in s])
    with (out/'horizons.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
