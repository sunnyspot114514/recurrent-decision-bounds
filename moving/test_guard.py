"""Run with paths to an existing Mars replay, as in run.sh."""
import numpy as np
from model import guard

# Same marginals, different dependence. Runner identity alternates across draws.
order=np.array([[[0,1,2]],[[0,2,1]]])
gaps=np.array([[[2.,6.]],[[4.,6.]]])
response=np.array([[[0.,1.,3.]]])
assert guard(order,gaps,response)[0,0]==0
assert guard(order,gaps[::-1],response)[0,0]==.5

# All paths change at the second tick and recover on the third.
order=np.repeat(order,3,axis=1)
gaps=np.array([[[4.,6.],[.5,6.],[4.,6.]]]*2)
response=np.repeat(response,3,axis=1)
assert np.array_equal(guard(order,gaps,response)[0,:3],[0,1,0])

# Compare vectorized guard against direct argmax reconstruction.
rng=np.random.default_rng(412)
u=rng.normal(size=(7,5,6))
d=rng.normal(size=(4,5,6))
idx=np.argsort(-u,axis=-1)
v=np.take_along_axis(u,idx,-1)
f=guard(idx,v[...,:1]-v[...,1:],d)
change=(u[None]+d[:,None]).argmax(-1)!=u.argmax(-1)
assert np.array_equal(f[:,:5],(change&(change.cumsum(-1)==1)).mean(1))
assert np.array_equal(f[:,5:10],change.mean(1))
