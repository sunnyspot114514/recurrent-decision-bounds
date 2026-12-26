"""Exact integer tests of readout preservation for two piecewise-linear recurrences."""
from fractions import Fraction
from contractive import trajectories, preserves

def update(x,scale,u,alt):
    # x/scale is the state. Result is in units of 1/(16*scale).
    hinge=max(0,2*x-scale)
    if alt:
        return 12*scale+2*x+2*hinge if u else 6*x-2*hinge
    return 4*x+hinge+11*u*scale

def exact_states(t,alt):
    a=[0]
    scale=1
    for _ in range(t):
        a=[update(x,scale,u,alt) for u in (0,1) for x in a]
        scale*=16
    return a,scale

def rounded_states(t,b,alt):
    a=[0]
    scale=1<<b
    for _ in range(t):
        a=[update(x,scale,u,alt)//16 for u in (0,1) for x in a]
    return a,scale

def check(a,q,scale,grid):
    # Downward truncation keeps the lower endpoint below the midpoint.
    assert all(y*scale<=x*grid for x,y in zip(a,q))
    return all(2*z*scale>(x+y)*grid for x,y,z in zip(a,a[1:],q[1:]))

def intervals(n,alt):
    pairs=[(0,1)]
    scale=1
    for _ in range(n):
        pairs=[(update(x,scale,u,alt),update(y,scale,u,alt)) for u in (0,1) for x,y in pairs]
        scale*=16
    return pairs,scale

def bounds(t,alt):
    a,S=exact_states(t,alt)
    assert len(set(a))==1<<t and all(x<y for x,y in zip(a,a[1:]))
    if t<=8 and not alt:
        assert trajectories(t)==[Fraction(x,S) for x in a]
    def ok(b):
        q,G=rounded_states(t,b,alt)
        val=check(a,q,S,G)
        if t<=7 and not alt:
            assert val==preserves(trajectories(t),trajectories(t,b))
        return val
    first=next(b for b in range(4*t+3) if ok(b))
    if not alt:
        assert first==(4 if t==2 else 2*t-1)
    if t==1:return
    p,den=intervals(t-2,alt)
    d=min(y-x for x,y in p)
    if t>2:
        expected=Fraction(1,4*8**(t-3)) if alt else Fraction(5,16*4**(t-3))
        assert Fraction(d,den)==expected
    lower=max(t,next(b for b in range(4*t+3) if (1<<b)*d>den))
    gap=min(y-x for x,y in zip(a,a[1:]))
    # Direct gap upper certificate using recurrent error < grid_step / (1-rho).
    upper=next(b for b in range(4*t+3) if 16*S<=5*gap*(1<<b))
    assert lower<=first<=upper and ok(upper)
    print('alternating' if alt else 'relu',t,1<<t,lower,first,upper,Fraction(d,den))

if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    print('cell T histories lower minimum upper d(T-2)')
    for alt in (False,True):
        for t in range(1,17):bounds(t,alt)
