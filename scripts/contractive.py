"""Exact grid calculations for a nonlinear scalar ReLU recurrence, no float arithmetic."""
from fractions import Fraction as F
def apply(x,u):
    return x/4+max(F(0),x-F(1,2))/8+u*F(11,16)
def trajectories(t,b=None):
    v=[F(0)]
    for _ in range(t):
        v=[apply(h,u) for u in (0,1) for h in v]
        if b is not None:
            v=[F(int(x*(1<<b)),1<<b) for x in v]
    return v
def preserves(exact,rounded):
    # The two closest queries suffice by monotonicity of threshold decisions.
    return all(2*rounded[i]<=x+y<2*rounded[i+1] for i,(x,y) in enumerate(zip(exact,exact[1:])))
def first(test):
    return next(b for b in range(100) if test(b))
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    print('T classes code_bits packing anchor grid_min grid_upper')
    for t in range(2,11):
        values=trajectories(t)
        assert len(values)==2**t and all(x<y for x,y in zip(values,values[1:]))
        rho,low,gamma=F(3,8),F(1,4),F(3,8)
        lower=max(t,max(first(lambda b: (1<<b)*rho**(t-m) >= 2**m-1) for m in range(2,t+1)))
        anchor=first(lambda b: values[1]*(1<<b)>=1)
        assert values[0]==0 and values[1]==F(25,128)*F(1,4)**(t-2)
        upper=first(lambda b: 2*F(1,1<<b)*sum(rho**j for j in range(t))<=gamma*low**(t-1))
        observed=first(lambda b: preserves(values,trajectories(t,b)))
        assert max(lower,anchor)<=observed<=upper and preserves(values,trajectories(t,upper))
        print(t,len(values),t,lower,anchor,observed,upper)
