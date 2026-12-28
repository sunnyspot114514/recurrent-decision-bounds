"""Two training transitions per world. No test suffix inputs. Run from icwm/."""
import sys
from pathlib import Path
import numpy as np
from predict import phi, signal
from joint_states import read

def schedules():
    for key,pair in [('early',[4,5]),('gap',[4,7]),('ends',[4,9]),('late',[8,9])]:
        yield key,np.tile(pair,(64,13,1))
    # Per board all six targets occur four times in the 12 perturbed worlds.
    # Cycle direction assignment three times. Clean always uses (4,5).
    for k in range(3):
        for key,pairs in [('near',[[4,5],[6,7],[8,9]]),('far',[[4,7],[5,8],[6,9]])]:
            idx=(np.arange(64)[:,None]+np.arange(12)[None,:]//4+k)%3
            a=np.concatenate([np.tile([4,5],(64,1,1)),np.array(pairs)[idx]],axis=1)
            assert all(np.array_equal(np.bincount(x.ravel())[4:],[5,5,4,4,4,4]) for x in a)
            yield key+str(k),a

def fit(train,sched):
    X=[];Y=[];phase=[]
    for (s,z),pairs in zip(train,sched):
        t=pairs-4
        j=np.arange(13)[:,None]
        X.append(phi(z[t,j],s,True).reshape(-1,162))
        Y.append(z[t+1,j].reshape(-1,73))
        phase.append(np.repeat(t.ravel(),len(s)))
    x,y,h=np.vstack(X),np.vstack(Y),np.concatenate(phase)
    assert len(x)==sum(len(s)*26 for s,_ in train)
    def solve(mask):
        a=x[mask];G=a.T@a
        return np.linalg.solve(G+.01*np.diag(np.maximum(G.diagonal(),1e-6)),a.T@y[mask])
    shared=solve(slice(None))
    yield '',[shared]*6
    if np.unique(h).size==6:
        f,g,k=[solve(m) for m in [h==0,(h==1)|(h==2),h>=3]]
        yield '_three',[f,g,g,k,k,k]

def forecast(early,weights):
    out=[]
    for s,x in early:
        states=[]
        for w in weights:
            x=phi(x,s,True)@w
            states.append(x[...,0])
        out.append(signal(np.array(states)))
    g=np.vstack(out)
    assert np.isfinite(g).all()
    return g

def main(root,folder):
    train=[]
    for i in range(64):
        s,e=read(root,i,'early')
        t,y=read(root,i,'train')
        assert np.array_equal(s,t)
        train.append((s,np.concatenate([e,y])))
    early=[]
    for i in range(2404,3172):
        s,e=read(root,i,'early')
        early.append((s,e[0]))
    a=np.loadtxt(root/'early.csv',delimiter=',',usecols=range(7))[-9216:]
    ok=a[:,5]==a[:,6]
    assert (a[:,0]==np.repeat(np.arange(2404,3172),12)).all()
    assert (a[:,4]==3).all()
    old=np.load(folder/'predictions.npz')
    assert np.array_equal(a[ok,:4],old['ids'])
    output={}
    for key,sched in schedules():
        for tag,w in fit(train,sched):
            g=forecast(early,w)[ok]
            if key=='early': np.testing.assert_allclose(g,old['secant64'],atol=1e-8,rtol=1e-8)
            # Retain exact alert order and first disagreement without storing all logits.
            first=np.where(g<0,np.arange(4,10),10).min(1)
            ranks=np.argsort(np.argsort(g.min(1),kind='stable'))
            output[key+tag]=np.column_stack([first,ranks,g.argmin(1)+4]).astype(np.int16)
    np.savez_compressed(folder/'sampling.npz',ids=old['ids'],**output)

if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))
