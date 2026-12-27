"""Closed-form checks of the two radii and a curved endpoint constraint."""
from math import sqrt, hypot, isclose
def bounds(m,a,k):
    lower=2*m/(a+sqrt(a*a+2*k*m))
    upper=2*m/(a+sqrt(a*a-2*k*m)) if a*a>2*k*m else None
    return lower,upper
for m in (.01,.1,.4,1):
    for a in (.5,1,2):
        for k in (0,.1,.5,1,2):
            lo,hi=bounds(m,a,k)
            assert abs(m-a*lo-k*lo**2/2)<1e-12
            if hi is None:
                assert k>0 and m-a*a/(2*k)>=-1e-12
            else:
                assert abs(m-a*hi+k*hi**2/2)<1e-12
                assert lo<=hi and m-a*hi*1.000001+k*(hi*1.000001)**2/2<0
            if not k: assert isclose(lo,m/a) and lo==hi
u=1-sqrt(.8)
lo,hi=bounds(.1,1,sqrt(2))
assert lo<hypot(u,u*u/2)<hi<1
assert abs(.1-u+u*u/2)<1e-12 and .1-.11+.11**2/2<0
print('60 scalar cases and curved fiber passed',lo,hypot(u,u*u/2),hi)
