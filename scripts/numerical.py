"""Offline quantized endpoint audit. Uses Section 15 probe ABI."""
from scipy.optimize import minimize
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
    if replay and 2*m.shape[1]>=24: return []
    if bounds:
        if 2*m.shape[1]<24: return []
        plus=np.array([observe(d,range(7)) for d in .025*np.eye(24)])
        minus=np.array([observe(-d,range(7)) for d in .025*np.eye(24)])
        B=((plus-minus)/.05).transpose(1,2,0)
    else:
        B=jac(zero,range(7),.025)
    E=B[[0,6]].reshape(-1,24)
    e=m[[0,6]].ravel()
    U=kernel(E)
    V=B[1:6].reshape(-1,24)
    margins=m[1:6].ravel()
    # Common target with the shortest unconstrained linear crossing distance.
    j=np.argmax(np.linalg.norm(V,axis=1)/margins)
    k=1+j//len(m[0])
    col=j%len(m[0])
    v=V[j]
    gap=margins[j]
    _,s,vt=np.linalg.svd(E,full_matrices=True)
    sv=np.zeros(24)
    sv[:len(s)]=s
    R=.5
    if bounds:
        assert not U.shape[1]
        # Rows solve E.T lambda = -v in the affine model.
        lam=-np.linalg.lstsq(E.T,V.T,rcond=None)[0].T
        residual=R*np.linalg.norm(V+lam@E,axis=1)
        plain=R*np.linalg.norm(V,axis=1)
        spec=np.linalg.norm(V,axis=1)*np.sqrt(len(e))/sv[-1]
        out=[]
        for p in range(17):
            q=2.**p
            lower=e-np.floor(e*q)/q
            upper=1/q-lower
            box=residual+abs(lam).sum(1)/q
            phase=residual+np.maximum(lam,0)@upper+np.maximum(-lam,0)@lower
            assert np.all(phase<=box+1e-8)
            jacq=(np.floor(plus[:,[0,6]]*q)-np.floor(minus[:,[0,6]]*q)).reshape(24,-1).T/(q*.05)
            sq=np.linalg.svd(jacq,compute_uv=False)
            error=np.linalg.norm(jacq-E,2)
            def ratio(d): return np.max(np.minimum(d,plain)/margins)
            out.append((i,p,sv[-1],sum(sq>1e-6*sq[0]),error,ratio(spec/q),ratio(box),ratio(phase)))
        return out
    def unit(d): return d/np.linalg.norm(d)
    def clip(d): return d/max(1,np.linalg.norm(d)/R)
    def flat(x):
        return observe(x,[0,6]).ravel()-e
    def qp(H,lo,hi,vec,ref):
        # Project a requested step onto a ball intersected with endpoint slabs.
        C=np.vstack([H,-H])
        b=np.r_[lo,-hi]
        cons=[dict(type='ineq',fun=lambda z:C@z-b,jac=lambda z:C),
              dict(type='ineq',fun=lambda z:R*R-z@z,jac=lambda z:-2*z)]
        sol=minimize(lambda z:.5*z@z-vec@z,ref,jac=lambda z:z-vec,
                     constraints=cons,method='SLSQP',options={'ftol':1e-10,'maxiter':60})
        return clip(sol.x) if sol.success and np.min(C@sol.x-b)>-1e-7 else None
    rows=[]
    def save(name,b,x,cost,failed=0):
        assert np.linalg.norm(x)<=R+1e-8
        z=observe(x,range(7))
        f=z[[0,6]].ravel()
        drift=abs(f-e)
        keep=int(f.min()>0)
        flip=int(z[1:6].min()<0)
        # First bit depth separating the two endpoint records.
        bits=next((p for p in range(25) if not np.array_equal(np.floor(e*2**p),np.floor(f*2**p))),25)
        if witness and name=='cell_repair' and b==8:
            assert i==2616 and keep and flip and bits==9
            with (path/'witness.csv').open('w') as fobj:
                wr=csv.writer(fobj,lineterminator='\n')
                wr.writerow('id step winner rival clean perturbed clean8 changed8 clean9 changed9'.split())
                for t in range(7):
                    for a_idx,square in enumerate(np.delete(legal,w[t])):
                        h0,h1=m[t,a_idx],z[t,a_idx]
                        wr.writerow([i,t+3,legal[w[t]],square,h0,h1,
                                     *[int(np.floor(h*2**q)) for q in (8,9) for h in (h0,h1)]])
            np.savetxt(path/'witness_vector.csv',x,header='coefficient',comments='')
        rows.append((i,U.shape[1],sv[-1],name,b,np.linalg.norm(x),keep,flip,
                     bits,drift.max(),int(z[k,col]<0),gap,z[1:6].min(),cost,failed,
                     int((z==0).any()),np.linalg.norm(E@x,np.inf),float(v@x+gap)))
    def target(P):
        M=V@P
        a=np.argmax(np.linalg.norm(M,axis=1)/margins)
        return -R*(P@unit(M[a]))
    if replay:
        assert U.shape[1]
        # Reproduce the original descending radius-0.5 correction exactly.
        x=target(U)
        before=calls
        f=flat(x)
        for it in range(6):
            if max(abs(f))<5e-5: break
            A=jac(x,[0,6],.003).reshape(-1,24)
            dx=np.linalg.lstsq(np.vstack([A,x/R]),np.r_[-f,0],rcond=1e-6)[0]
            for scale in (1,.5,.25,.125):
                y=R*unit(x+scale*dx)
                g=flat(y)
                if np.linalg.norm(g)<np.linalg.norm(f):
                    x,f=y,g
                    break
            else: break
        save('corrected',-1,x,calls-before)
        return rows
    save('current_target',-1,target(kernel(B[0])),0)
    if U.shape[1]:
        save('endpoint_target',-1,target(U),0)
    save('weakest',-1,-R*vt[-1]*np.sign(v@vt[-1]),0)
    save('gap',-1,-R*unit(v),0)
    for b in (2,5,8):
        step=2.**(-b)
        l=np.floor(e/step)*step-e
        u=l+step
        width=step/2
        # Smooth spectral proxy for endpoint visibility, scaled to radius.
        ridge=vt.T@((vt@v)/(sv**2+(width/R)**2))
        save('ridge',b,-R*unit(ridge),0)
        for name in ('symmetric','cell'):
            lo,hi=(-width*np.ones_like(e),width*np.ones_like(e)) if name=='symmetric' else (l,u)
            # Reserve ten percent of each distance to the relevant bin face.
            lo=.9*lo
            hi=.9*hi
            x=qp(E,lo,hi,-2*unit(v),zero)
            failed=int(x is None)
            if failed: x=zero.copy()
            save(name,b,x,0,failed)
            # Same frozen derivative repair for both slab models. Keep failures.
            before=calls
            best=x
            loss=np.inf
            for it in range(6):
                f=flat(x)
                over=f-np.clip(f,lo,hi)
                err=np.linalg.norm(over)
                if err<loss: best,loss=x,err
                if err<1e-6 or it==5: break
                # Project the residual onto the allowed box with a regularized inverse.
                dx=np.linalg.lstsq(np.vstack([E,.02*np.eye(24)]),np.r_[-over,np.zeros(24)],rcond=1e-7)[0]
                x=clip(x+.8*dx)
            save(name+'_repair',b,best,calls-before,failed)
    return rows

witness='--witness' in sys.argv
bounds='--bounds' in sys.argv
replay='--replay' in sys.argv
if __name__=='__main__':
    lib,file,out,n=sys.argv[1:5]
    data=Path(file).read_text().splitlines()[1:]
    assert len(data)==3172 and 0<int(n)<=768
    path=Path(out)
    path.mkdir(exist_ok=True,parents=True)
    if witness:
        start(lib)
        board((2616,data[2616]))
        sys.exit(0)
    with Pool(6,start,(lib,)) as pool, (path/('bounds.csv' if bounds else 'previous.csv' if replay else 'audit.csv')).open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        if bounds:
            wr.writerow('id bits sigma quantized_rank operator_error spectral box phase'.split())
        else:
            wr.writerow('id nullity sigma method bits norm keep flip separate drift target gap min_mid repair_calls failure tie predicted_drift predicted_gap'.split())
        for k,rows in enumerate(pool.imap(board,enumerate(data[2404:2404+int(n)],2404))):
            wr.writerows(rows)
            if k%32==0: f.flush(); print(k+1,flush=True)
