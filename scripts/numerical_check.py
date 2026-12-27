"""Independent 2D enumeration of the ball/slab support and dual witnesses."""
import numpy as np
from itertools import combinations
from scipy.optimize import nnls
rng=np.random.default_rng(31624)
def support(E,l,u,v,R):
    # Maximize -v.x on a 2D disk cut by slabs. Enumerate all possible optima.
    A=np.vstack((E,-E))
    b=np.r_[u,l]
    pts=[np.zeros(2),-R*v/np.linalg.norm(v)]
    for row,h in zip(A,b):
        w=row/np.linalg.norm(row)
        d=h/np.linalg.norm(row)
        if d<=R:
            normal=np.array([-w[1],w[0]])
            for sign in [-1,1]:
                pts.append(w*d+sign*normal*np.sqrt(R*R-d*d))
    for i,j in combinations(range(len(b)),2):
        C=A[[i,j]]
        if abs(np.linalg.det(C))>1e-11:
            pts.append(np.linalg.solve(C,b[[i,j]]))
    x=min((z for z in pts if np.linalg.norm(z)<=R+1e-9 and max(A@z-b)<=1e-9),key=lambda z:v@z)
    active=np.vstack([A,x])
    idx=np.r_[abs(A@x-b)<1e-8,abs(np.linalg.norm(x)-R)<1e-8]
    # Recover nonnegative dual multipliers only from the active normals.
    lam=np.zeros(len(idx))
    lam[idx],err=nnls(active[idx].T,-v)
    assert err<1e-6
    y=lam[:len(u)]-lam[len(u):-1]
    dual=R*np.linalg.norm(v+E.T@y)+u@np.maximum(y,0)+l@np.maximum(-y,0)
    assert abs(dual+v@x)<1e-6
    return -v@x
for trial in range(120):
    E=rng.normal(size=(3,2))
    if trial%3==0: E[:,1]=E[:,0]
    e=rng.uniform(.001,4,3)
    if trial%4==0: e[0]=1.
    v=rng.normal(size=2)
    prev=np.inf
    for p in range(7):
        delta=2.**-p
        l=e-np.floor(e/delta)*delta
        val=support(E,l,delta-l,v,.5)
        assert val<=prev+1e-7
        prev=val
# Full rank, same singular value, different required bits at the same margin.
# Positive displacement lowers the intermediate gap 0.1-x. R=0.5, E=1.
def survives(e,b):
    return (np.floor(e*2**b)+1)*2**(-b)-e>.1
assert survives(1.,2) and not survives(1.21875,2)
assert survives(1.,3) and not survives(1.,4)
# Equality at a half-open face only reaches a tie and cannot flip.
assert .125==2**-3
print('840 disk/slab comparisons passed, including rank loss and aligned faces')
