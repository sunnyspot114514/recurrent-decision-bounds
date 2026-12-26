"""Check the parametric two-slope example and its explicit failing pair."""
def layer(nums, scale, u, m):
    offset=u*(m-2)*scale
    if u:return [offset+x+max(0,2*x-scale) for x in nums]
    return [3*x-max(0,2*x-scale) for x in nums]

def exact(t,m):
    v=[0]
    den=1
    for _ in range(t):
        v=layer(v,den,0,m)+layer(v,den,1,m)
        den*=m
    return v

def trunc(t,m,b):
    v=[0]
    for _ in range(t):
        v=[x//m for a in (0,1) for x in layer(v,1<<b,a,m)]
    return v

def verify(t,k):
    m=1<<k
    b=k*(t-1)
    v=exact(t,m)
    q=trunc(t,m,b)
    r=trunc(t,m,b-1)
    # v is in units of M^-T. q and r are in units of M^(1-T) and twice that.
    assert all(x<y for x,y in zip(v,v[1:]))
    assert all(x//m==z and x//(2*m)==w for x,z,w in zip(v,q,r))
    assert all(2*m*q[i]<=x+y<2*m*q[i+1] for i,(x,y) in enumerate(zip(v,v[1:])))
    j=sum(1<<i for i in range(1,t,2))
    assert v[j+1]-v[j]==2*m-6 and v[j]%(2*m)==0
    assert r[j]==r[j+1] and 4*m*r[j+1]<=v[j]+v[j+1]
    return len(v)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    print('k  T_range  states_checked  b_at_T16  failures_at_b_minus_one')
    for k in range(3,11):
        checks=[verify(t,k) for t in range(2,17)]
        print(k,'2..16',sum(checks),15*k,len(checks))
