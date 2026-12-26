"""Exact integer checks for a scalar cell and exhaustive finite nonlinear pilots."""
import math,random
def scalar(k,t):
    m=1<<k
    nums=[0]
    for j in range(t):
        nums=nums+[v+(m-1)*m**j for v in nums]
    assert len(set(nums))==1<<t
    assert min(b-a for a,b in zip(nums,nums[1:]))==m-1
    target=k*(t-1)+1
    for b in range(target+1):
        floors=[u>>(k*t-b) for u in nums]
        if b<target:
            assert floors[0]==floors[1]
        else:
            assert len(set(floors))==1<<t
            for j,u in enumerate(nums):
                code=0
                for bit in range(t):
                    code=(code+(((j>>bit)&1)*(m-1)<<b))//m
                assert code==floors[j]
                if j:
                    assert 2*(code<<(k*t-b))>nums[j-1]+u
    return target
def recurrent(cell,seed):
    rng=random.Random(seed)
    d=3
    mats=[[[rng.uniform(-1.25,1.25) for _ in range(d+2)] for _ in range(d)] for _ in range(3)]
    read=[rng.uniform(-1,1) for _ in range(d)]
    def dot(w,h):return sum(a*b for a,b in zip(w,h))
    def layer(n,h,x,fn):return tuple(fn(dot(w,h+(x,1.))) for w in mats[n])
    def sigmoid(u):return 1/(1+math.exp(-u))
    def step(h,x):
        if cell=='tanh':return layer(0,h,x,math.tanh)
        reset=layer(1,h,x,sigmoid)
        keep=layer(2,h,x,sigmoid)
        new=layer(0,tuple(a*b for a,b in zip(h,reset)),x,math.tanh)
        return tuple(z*a+(1-z)*b for a,b,z in zip(h,new,keep))
    def signature(h,n):
        ans=(int(dot(read,h)>=0),)
        if not n:return ans
        return ans+signature(step(h,-1.),n-1)+signature(step(h,1.),n-1)
    states=[(0.,)*d]
    for _ in range(8):states=[step(h,x) for h in states for x in (-1.,1.)]
    refs=[signature(h,4) for h in states]
    classes=len(set(refs))
    bits=(classes-1).bit_length()
    # Quantize once at the cut. Each coordinate uses b bits on [-1,1].
    for b in range(1,41):
        scale=1<<(b-1)
        def code(h):return tuple(min(2*scale-1,max(0,math.floor((v+1)*scale))) for v in h)
        if all(signature(tuple((i+.5)/scale-1 for i in code(h)),4)==r for h,r in zip(states,refs)):
            assert d*b>=bits
            return classes,bits,b
    raise ValueError('No passing grid in 1..40')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    for k in range(1,7):
        row=[scalar(k,t) for t in range(1,13)]
        print('k',k,'minimum grid bits for T=1..12',row)
    for cell in ('tanh','GRU'):
        for seed in range(5):
            n,b,q=recurrent(cell,seed)
            print(cell,seed,'classes',n,'cut bits',b,'grid per coordinate',q,'grid total',3*q)
