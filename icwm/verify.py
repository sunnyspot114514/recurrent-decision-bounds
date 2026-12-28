"""Algebra, direct surrogate rollout identity and replay integrity."""
import numpy as np
from fractions import Fraction
from math import prod
from pathlib import Path
from predict import roll,phi,signal
rng=np.random.default_rng(211)
for m in range(1,21):
    def F(x):
        return x+1-prod(Fraction(x-i,-1-i) for i in range(m+1))
    def H(x):
        return F(x)-2*prod(Fraction(x-i,m-i) for i in range(-1,m))
    assert F(-1)==H(-1)==-1 and F(m)==m+1 and H(m)==m-1
    assert all(F(i)==H(i)==i+1 for i in range(m))
for i in range(100):
    x=rng.normal(size=(13,8,73))
    s=np.arange(8)
    W=rng.normal(size=(162,73))*.018
    g=roll(s,x,[W,W],'secant')
    seq=[]
    for _ in range(6):
        x=phi(x,s,True)@W
        seq.append(x[...,0])
    assert np.allclose(g,signal(np.array(seq)),rtol=0,atol=1e-11)
    da=rng.uniform(-.01,.01,np.shape(seq))
    assert abs(signal(np.array(seq)+da)-g).max()<=.02000001
def boards(folder):
    lines=Path(folder,'prefixes.csv').read_text().splitlines()[1:]
    assert len(lines)==3172
    def key(line):
        a=np.zeros((8,8),int)
        a[3,3]=a[4,4]=-1
        a[3,4]=a[4,3]=1
        for c,d in zip(line[::2],line[1::2]):
            u,v=ord(c)-97,int(d)-1
            assert not a[u,v]
            flips=[]
            for du,dv in np.ndindex(3,3):
                du-=1;dv-=1
                if du==dv==0: continue
                i,j=u+du,v+dv;path=[]
                while 0<=i<8 and 0<=j<8 and a[i,j]==-1:
                    path.append((i,j));i+=du;j+=dv
                if 0<=i<8 and 0<=j<8 and a[i,j]==1: flips.extend(path)
            assert flips
            for pos in flips: a[pos]=1
            a[u,v]=1
            a*=-1
        return min(np.rot90(b,k).tobytes() for b in (a,a.T) for k in range(4))
    keys=[key(x) for x in lines]
    assert len(set(keys))==3172
    tab=np.genfromtxt(Path(folder,'timing.csv'),delimiter=',',names=True)
    for k in tab.dtype.names:
        if k.endswith('_B'): assert (tab[k]<10).sum()==3419
    return keys
a,b=boards('replay'),boards('fresh')
assert a[:2404]==b[:2404] and not set(a)&set(b[2404:])
print('Verified 20 counterexamples, 100 secant and margin checks, both D4 splits and alert budgets.')
c=boards('confirm')
assert c[:2404]==a[:2404] and not (set(a)|set(b))&set(c[2404:])
from sampling import schedules
plans=dict(schedules())
for k in range(3):
    for name in ['near','far']:
        p=plans[name+str(k)]
        assert np.all(np.diff(p[:,1:,:],axis=2)==(1 if name=='near' else 3))
        assert all(np.array_equal(np.sort(p[i].ravel()),np.repeat(np.arange(4,10),[5,5,4,4,4,4])) for i in range(64))
for folder in ['replay','fresh','confirm']:
    diag=np.genfromtxt(Path(folder,'diagnostic.csv'),delimiter=',',names=True)
    assert np.allclose(diag['free_mse'],diag['reset_mse']+diag['propagation_mse']+diag['cross'])
    assert (diag['propagation_mse'][diag['step']==4]==0).all()
print('Confirmed three disjoint test sets, balanced exposure and error identities.')
d=boards('holdout')
assert a[:2404]==d[:2404] and not (set(a)|set(b)|set(c))&set(d[2404:])
from active import plans
for folder in ['replay','fresh','confirm','holdout']:
    f=Path(folder)
    alloc=np.genfromtxt(f/'allocation.csv',delimiter=',',names=True)
    for name,s in plans(alloc['pressure'].reshape(64,13)[:,1:]):
        assert np.array_equal(s.ravel(),alloc[name])
    z=np.load(f/'active.npz')
    meta=z['ids']
    for name in z.files[1:]:
        first,rank,best=z[name].T
        assert np.array_equal(np.sort(rank),np.arange(len(rank)))
        assert np.all((4<=first)&(first<=10)) and np.all((4<=best)&(best<=9))
    assert np.array_equal(meta,np.load(f/'reference.npz')['ids'])
print('Verified fourth split, paired schedules and ranks.')
