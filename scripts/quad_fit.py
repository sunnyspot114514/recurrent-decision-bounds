"""Lock all step-3 forecasts without reading any test suffix."""
import sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from timing_fit import labels
from joint_states import N,TOTAL,read,inputs,moments,fit,forecast,describe
root=Path(sys.argv[1])
e=np.loadtxt(root/'early.csv',delimiter=',')
assert e.shape==(TOTAL*12,303) and np.isfinite(e).all() and (e[:,4]==3).all()
assert np.array_equal(e[:,0],np.repeat(np.arange(TOTAL),12))
tr=e[:,0]<N
ok=e[:,5]==e[:,6]
test=~tr&ok
train=tr&ok
y=labels(root/'train.csv',e[tr])[ok[tr]]
def first(gap):
    return np.where(gap<0,np.arange(4,10),10).min(axis=1)
def frozen():
    # Same A K^h d as the earlier operator. Only add curvature of the early margin map.
    out=[]
    with open(root/'gram') as src,open(root/'curve') as curve,open(root/'projected') as directions:
        for i in range(TOTAL):
            block=[next(src) for _ in range(49)]
            if i<N:continue
            A=np.array([list(map(float,row.split(',')[2:-j-1])) for j,row in enumerate(block[:24])]).T
            margins=np.array(list(map(float,block[-1].split(',')[1:])))
            for axis in range(3):
                deriv=[];second=[]
                for h in range(6):
                    v=np.fromstring(next(directions),sep=' ')
                    deriv.append(A@v)
                    pair=[]
                    for size in (.05,.025):
                        board,j,t,*b=map(float,next(curve).split(','))
                        assert (board,j,t)==(i,6*axis+h,size)
                        pair.append(b)
                    second.append(pair)
                for r in (.5,1.):
                    for sign in (1,-1):
                        linear=margins+sign*r*np.array(deriv)
                        pred=np.concatenate([linear[:,None,:],linear[:,None,:]+r*r*np.array(second)],axis=1)
                        out.append(first(pred.min(2).T))
        assert not curve.read().strip() and not directions.read().strip()
    return np.array(out)

def monomials(z):
    # Symmetric block per spin plus centered logit squared.
    d=z[1:]-z[0]
    v=d[:,:,1:].reshape(-1,24,3)
    i,j=np.triu_indices(3)
    return np.column_stack([d[:,:,0].reshape(-1)**2,(v[:,:,i]*v[:,:,j]).reshape(-1,144)])
def residual_fit(w):
    # Fit the residual of the previous fixed response. No first-order coefficients change.
    xx=np.zeros((145,145));xy=np.zeros((145,6))
    for i in range(N):
        sq,z=read(root,i,'early')
        s,q=read(root,i,'train')
        assert np.array_equal(sq,s)
        phi=monomials(z[0])
        target=(q[:,1:,:,0]-q[:,:1,:,0]).reshape(6,-1).T
        resid=target-inputs(sq,z[0])[1]@w[1][:,::73]
        xx+=phi.T@phi
        xy+=phi.T@resid
    return np.linalg.solve(xx+.01*np.diag(np.maximum(xx.diagonal(),1e-6)),xy)

print('Early curvature and trajectory fits',flush=True)
frozen_pred=frozen()
stats=moments(root)
weights=[fit(stats,k) for k in range(4)]
block=residual_fit(weights[3])
joint=[];direct=[]
save_signal='crossing' in sys.argv[2:]
if save_signal:
    from crossing_signal import signal
    signals=[]
for i in range(TOTAL):
    w=weights[i%3 if i<N else 3]
    sq,z,c,d=forecast(root,i,w)
    a,b,gap=describe(c,d,z)
    joint.append(np.column_stack([a,b]))
    if save_signal:
        joint_scores=np.concatenate([c[:,None,:,0],c[:,None,:,0]+d[...,0].transpose(1,0,2)],axis=1)
        z_scores=np.stack([(inputs(sq,z[j:j+1])[0]@w[0][:,::73]).T for j in range(13)],axis=1)
        signals.append(np.hstack([signal(z[None,...,0]),signal(joint_scores),signal(z_scores)]))
    if i<N:continue
    # Linear counterfactual plus half the change of its coefficients along the displacement.
    ds=z[1:,:,1:]-z[:1,:,1:]
    half=.5*(ds**2)@w[1][73:145,::73]
    poly=(monomials(z)@block).reshape(12,len(sq),6)
    # Independent Taylor check using the clean quadratic polynomial itself.
    x0=inputs(sq,z)[0]
    clean_second=ds**2@w[0][73:145,::73]
    exact=np.stack([(inputs(sq,z[j:j+1])[0]-x0)@w[0][:,::73] for j in range(1,13)])
    clean_first=exact-clean_second
    def crossing(delta):
        score=c[:,:,0]
        pert=score[None,:,:]+delta.transpose(0,2,1)
        return first(np.where(pert.argmax(2)==score.argmax(1),1,-1))
    linear=d[:,:,:,0].transpose(0,2,1)
    raw=crossing(linear)
    assert np.array_equal(raw,first(gap))
    direct.append(np.column_stack([raw,crossing(linear+half),crossing(linear+poly),
                                   crossing(clean_first),crossing(exact)]))
f=np.vstack(joint)
assert f.shape==(len(e),54) and np.isfinite(f).all()
X=StandardScaler().fit(f[train]).transform(f)
model=LogisticRegression(C=.0002,max_iter=1000).fit(X[train],y)
assert np.array_equal(model.classes_,np.arange(4,11))
p=model.predict_proba(X[test])
pred=np.column_stack([frozen_pred,np.vstack(direct)])[ok[~tr]]
header='board,axis,radius,sign,frozen1,frozen2,frozen2_small,joint1,joint2,block2,clean1,clean2,p4,p5,p6,p7,p8,p9,p10'
np.savetxt(root/'predictions.csv',np.column_stack([e[test,:4],pred,p]),fmt='%.10g',delimiter=',',header=header,comments='')
np.savetxt(root/'eligibility.csv',e[~tr,:7],fmt='%.10g',delimiter=',')

if save_signal:
    np.savez(root/'cross_features.npz',base=f,signals=np.vstack(signals))
