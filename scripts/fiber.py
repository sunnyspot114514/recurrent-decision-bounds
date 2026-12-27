"""Paired retrospective interventions in the Section 14 MarsMV4 coordinate chart."""
import csv, ctypes as c, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np

def start(lib):
    global model
    model=c.CDLL(lib)
    model.setup.restype=c.c_uint64
    model.evaluate.argtypes=[c.c_int]+[c.c_void_p]*3
    model.init_model()

def kernel(a):
    _,s,v=np.linalg.svd(a,full_matrices=True)
    return v[sum(s>1e-6*s[0]):].T

def board(pair):
    i,line=pair
    mask=model.setup(i,line.encode())
    legal=[j for j in range(64) if mask>>j&1]
    zero=np.zeros(24)
    calls=0
    def logits(t,x,state=None):
        nonlocal calls
        calls+=1
        z=np.empty(64)
        model.evaluate(t,x.ctypes.data,z.ctypes.data,None if state is None else state.ctypes.data)
        return z[legal]
    clean=np.array([logits(t,zero) for t in range(3,10)])
    w=clean.argmax(1)
    def gaps(z,k):
        return np.delete(z[w[k]]-z,w[k])
    m=np.array([gaps(z,k) for k,z in enumerate(clean)])
    assert m.min()>0
    def observe(x,steps):
        return np.array([gaps(logits(k+3,x),k) for k in steps])
    def jac(x,steps,h):
        return np.stack([(observe(x+d,steps)-observe(x-d,steps))/(2*h)
                         for d in h*np.eye(24)],axis=-1)
    if (curvature or control) and 2*m.shape[1]>=24: return []
    B=jac(zero,range(7),.025)
    if curvature:
        E=B[[0,6]].reshape(-1,24)
        U=kernel(E)
        if not U.shape[1]: return []
        scaled=(B[1:6]@U)/m[1:6,:,None]
        d=scaled.reshape(-1,U.shape[1])[np.argmax(np.linalg.norm(scaled,axis=-1))]
        v=-U@(d/np.linalg.norm(d))
        a=B@v
        out=[]
        for h in (.05,.1):
            b=(observe(h*v,range(7))+observe(-h*v,range(7))-2*m)/h**2
            acc=-np.linalg.lstsq(E,b[[0,6]].ravel(),rcond=1e-6)[0]
            for r in (.5,1.):
                linear=m[1:6]+r*a[1:6]
                straight=linear+.5*r*r*b[1:6]
                curved=straight+.5*r*r*(B[1:6]@acc)
                out.append((i,r,h,linear.min(),straight.min(),curved.min(),
                            np.linalg.norm(acc),np.linalg.svd(E,compute_uv=False)[-1]))
        return out
    s1,s2=np.empty(4608),np.empty(4608)
    def spin(d):
        logits(3,d,s1)
        logits(3,-d,s2)
        return (s1-s2)/.05
    D=np.array([spin(d) for d in .025*np.eye(24)]).T
    Q=kernel(B[0])
    E=B[[0,6]].reshape(-1,24)
    U=kernel(E)
    V=np.linalg.svd(D@Q,full_matrices=False)[2]
    rng=np.random.default_rng(i+12897)
    def unit(x): return x/np.linalg.norm(x)
    dirs={'random':unit(rng.normal(size=24)), 'current':Q@unit(rng.normal(size=Q.shape[1])),
          'high':Q@V[0], 'low':Q@V[-1]}
    def target(P):
        scaled=(B[1:6]@P)/m[1:6,:,None]
        j=np.argmax(np.linalg.norm(scaled,axis=-1))
        d=scaled.reshape(-1,P.shape[1])[j]
        return P@unit(d),1/np.linalg.norm(d)
    dirs['current_target'],_=target(Q)
    rho=-1
    if U.shape[1]:
        dirs['endpoint_random']=U@unit(rng.normal(size=U.shape[1]))
        dirs['endpoint_target'],rho=target(U)
        dirs['corrected']=dirs['endpoint_target']
    if control:
        if not U.shape[1]: return []
        dirs={'corrected_random':dirs['endpoint_random']}
    setup_calls=calls
    rows=[]
    def residual(x):
        return (observe(x,[0,6])-m[[0,6]]).ravel()
    for name,d in dirs.items():
        for r in (.5,1.):
            for sign in (1,-1):
                before=calls
                x=sign*r*d
                if name.startswith('corrected'):
                    f=residual(x)
                    for it in range(6):
                        if max(abs(f))<5e-5: break
                        A=jac(x,[0,6],.003).reshape(-1,24)
                        dx=np.linalg.lstsq(np.vstack([A,x/r]),np.r_[-f,0],rcond=1e-6)[0]
                        for scale in (1,.5,.25,.125):
                            y=r*unit(x+scale*dx)
                            g=residual(y)
                            if np.linalg.norm(g)<np.linalg.norm(f):
                                x,f=y,g
                                break
                        else: break
                cost=calls-before
                assert abs(np.linalg.norm(x)-r)<1e-8
                b=observe(x,range(7))
                change=b.min(1)<0
                keep=(b[[0,6]]>0).all()
                mid=change[1:6].any()
                drift=abs(b[[0,6]]-m[[0,6]]).max()
                rows.append((i,len(legal),U.shape[1],rho,name,r,sign,int(keep),int(mid),
                             drift,int(keep and mid),int(keep and mid and drift<=.001),
                             b[1:6].min(),setup_calls,cost,int((b==0).any())))
    return rows

control='--control' in sys.argv
curvature='--curvature' in sys.argv
if __name__=='__main__':
    lib,file,out,n=sys.argv[1:5]
    data=Path(file).read_text().splitlines()[1:]
    assert len(data)==3172 and 0<int(n)<=768
    offset=3172-int(n) if "--last" in sys.argv else 2404
    path=Path(out)
    path.mkdir(exist_ok=True,parents=True)
    with Pool(6,start,(lib,)) as pool, (path/('curve.csv' if curvature else 'control.csv' if control else 'trials.csv')).open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        if curvature:
            wr.writerow('id radius h linear straight curved acceleration sigma'.split())
        else:
            wr.writerow('id legal nullity linear_radius method radius sign keep mid drift hidden strict min_mid shared_calls extra_calls tie'.split())
        for k,rows in enumerate(pool.imap(board,enumerate(data[offset:offset+int(n)],offset))):
            wr.writerows(rows)
            if k%16==0: f.flush(); print(k+1,flush=True)
