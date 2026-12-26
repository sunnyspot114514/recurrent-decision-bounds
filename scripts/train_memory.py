"""Train two-state recurrent ordinal recall models. Requires NumPy only."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from itertools import product
import csv,sys,json
import numpy as np
Y=np.array(list(product(range(4),repeat=2)))
X=(Y-1.5)/1.5
def forward(E,W,n,g,noise=0.,cache=False):
    h=E.copy()
    hist=[]
    for _ in range(n):
        c=np.tanh(h@W.T)
        if cache:hist.append((h,c))
        h=(1-g)*h+g*c+noise
    return (h,hist) if cache else h
def objective(E,W,n,g,rho):
    h,hist=forward(E,W,n,g,cache=True)
    # Lowest separation of adjacent target groups across either coordinate.
    # Soft maximum of the negative margins, normalized for backpropagation.
    q=h/(rho**n)
    m=q[J,K]-q[I,K]
    a=np.exp((m.min()-m)*60)
    weights=a/a.sum()
    dh=np.zeros_like(q)
    np.add.at(dh,(I,K),weights)
    np.add.at(dh,(J,K),-weights)
    dh/=rho**n
    dw=np.zeros_like(W)
    for prev,c in hist[::-1]:
        delta=g*dh*(1-c*c)
        dw+=delta.T@prev
        dh=(1-g)*dh+delta@W
    return -m.min()+np.log(a.sum())/60,dh,dw
I,J,K=np.array([(i,j,k) for i,j,k in product(range(16),range(16),range(2)) if Y[j,k]==Y[i,k]+1]).T
def train(rho,g,seed,n=32,steps=500):
    rng=np.random.default_rng(seed)
    E=np.clip(.73*X+rng.normal(0,.085,X.shape),-1,1)
    # A nonnegative dense recurrent candidate, projected onto row L1 balls.
    cap=(rho-(1-g))/g
    W=cap*np.array([[.95,.05],[.05,.95]])
    first=(E.copy(),W.copy())
    m=[np.zeros_like(p) for p in (E,W)]
    v=[p.copy() for p in m]
    best=1e9
    for step in range(1,steps+1):
        loss,dE,dW=objective(E,W,n,g,rho)
        if loss<best:
            best=loss
            saved=E.copy(),W.copy()
        for j,(p,grad) in enumerate(((E,dE),(W,dW))):
            m[j]=.9*m[j]+.1*grad
            v[j]=.999*v[j]+.001*grad**2
            rate=(.025 if j==0 else .01)*(.01+.99*(1-step/steps)**2)
            p-=rate*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)
        np.clip(E,-1,1,out=E)
        np.maximum(W,0,out=W)
        # Euclidean projection for two coordinates.
        for row in W:
            if row.sum()>cap:
                row[0]=np.clip((row[0]-row[1]+cap)/2,0,cap)
                row[1]=cap-row[0]
    return first,saved
def metrics(E,W,n,g,rho):
    # In an order-preserving recurrence the two extreme inputs attain all
    # coordinate bounds. Require strictly separated classes; thresholds may
    # be chosen for this horizon and specified error tolerance.
    def gap(e):
        lo=forward(E,W,n,g,-e)
        hi=forward(E,W,n,g,e)
        return float(np.min(lo[J,K]-hi[I,K]))
    norm=(1-g)+g*W.sum(axis=1).max()
    assert norm<=rho+1e-12 and W.min()>=0 and abs(E).max()<=1
    radius=1/(3*sum(rho**(-j) for j in range(1,n+1)))
    clean=gap(0)
    assert gap(radius*1.000001)<=0
    a,b=0.,radius*1.000001
    if clean>0:
        for _ in range(42):
            mid=(a+b)/2
            if gap(mid)>0:a=mid
            else:b=mid
        assert gap(a)>0 and gap(b)<=0
    else:b=0.
    return dict(norm=norm,clean_gap=clean,recall_all=int(clean>0),ceiling=radius,
                eps_lo=a,eps_hi=b,efficiency=a/radius)
def gradcheck():
    rng=np.random.default_rng(71)
    E=rng.uniform(-.7,.7,X.shape)
    W=np.array([[.7,.12],[.04,.78]])
    for g in (1.,.5):
        args=(5,g,.95)
        _,a,b=objective(E,W,*args)
        for P,D in [(E,a),(W,b)]:
            for idx in np.ndindex(P.shape):
                prev=P[idx]
                P[idx]=prev+1e-6
                left=objective(E,W,*args)[0]
                P[idx]=prev-1e-6
                right=objective(E,W,*args)[0]
                P[idx]=prev
                assert abs((left-right)/2e-6-D[idx])<1e-7
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    gradcheck()
    path=Path(sys.argv[1]);path.mkdir(exist_ok=True,parents=True)
    output=[];saved=[]
    for g,rho,seed in product([1.,.5],[.9,.95,.99],range(5)):
        name='tanh' if g==1 else 'leaky'
        models=train(rho,g,seed)
        for kind,(E,W) in zip(('initial','trained'),models):
            info=dict(cell=name,g=g,rho=rho,seed=seed,kind=kind)
            saved.append(dict(**info,E=E.tolist(),W=W.tolist()))
            for n in (8,16,32,56,96):
                output.append(dict(**info,n=n,**metrics(E,W,n,g,rho)))
        print(name,rho,seed,round(output[-2]['efficiency'],5),flush=True)
    with (path/'training.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator='\n')
        w.writeheader();w.writerows(output)
    (path/'weights.json').write_text(json.dumps(saved,indent=1)+'\n')
