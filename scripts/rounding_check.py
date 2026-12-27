"""Cross-check the lifted box bound against primal LPs and feasible rounded paths."""
import numpy as np
from scipy.optimize import linprog
rng=np.random.default_rng(1703)
strict=0
for case in range(120):
    n=4
    A=rng.uniform(-.75,.75,(n,2,2))
    c=rng.uniform(-1,1,(n,2))
    s=rng.normal(size=2)
    z=s.copy()
    J=np.zeros((2,2*n))
    obs=[]
    drift=[]
    errors=[]
    p=rng.integers(2,9,size=n)
    step=np.exp2(-p.astype(float))
    limits=np.repeat(step/2,2)
    for t in range(n):
        s=A[t]@s
        pre=A[t]@z
        z=np.rint(pre/step[t])*step[t]
        errors.extend(z-pre)
        J=A[t]@J
        J[:,2*t:2*t+2]+=np.eye(2)
        obs.append(c[t]@J)
        drift.append(c[t]@(z-s))
    assert max(abs(np.asarray(errors))-limits)<1e-14
    assert np.allclose(np.array(obs)@errors,drift,atol=1e-12,rtol=0)
    E=np.array(obs)[[0,3]]
    e=np.array([1.,1.125]) if case%2 else rng.uniform(.1,1.5,2)
    v=obs[1+case%2]
    for b in [0,2,5]:
        q=2.**(-b)
        l=e-np.floor(e/q)*q
        u=q-l
        result=linprog(v,A_ub=np.vstack([E,-E]),b_ub=np.r_[u,l],
                       bounds=np.column_stack([-limits,limits]),method='highs')
        assert result.success
        y=-result.ineqlin.marginals[:2]+result.ineqlin.marginals[2:]
        value=limits@abs(v+E.T@y)+u@np.maximum(y,0)+l@np.maximum(-y,0)
        assert abs(value+result.fun)<1e-7
        assert value<=limits@abs(v)+1e-7
        strict+=int(value<limits@abs(v)-1e-7)
print('120 finite paths and 360 LP checks passed. Tighter than y=0:',strict)
