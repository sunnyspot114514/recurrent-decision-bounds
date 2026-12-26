"""Paired board bootstrap for the locked timing predictions."""
import csv,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from timing_fit import labels
root=Path(sys.argv[1])
e=np.loadtxt(root/'eligibility.csv',delimiter=',')
assert e.shape==(768*12,7)
ok=e[:,5]==e[:,6]
y=labels(root/'test.csv',e)[ok]-4
p=np.loadtxt(root/'predictions.csv',delimiter=',',skiprows=1)
assert np.array_equal(p[:,:4],e[ok,:4])
probs=p[:,6:].reshape(len(y),9,7)
assert np.allclose(probs.sum(2),1) and (probs>0).all()
occur=y<6
ids=p[:,0].astype(int)-2404
print('events by step',np.bincount(y,minlength=7),'boards',len(set(ids)),len(set(ids[occur])))
rng=np.random.default_rng(1219)
idx=rng.integers(0,768,size=(3000,768))
def paired(v,mask):
    total=np.bincount(ids[mask],weights=v,minlength=768)
    count=np.bincount(ids[mask],minlength=768)
    return np.percentile(total[idx].sum(1)/count[idx].sum(1),[2.5,97.5])
names=['condition','snapshot','operator','both','joint','clean_only','delta_only','augmented','static']
with open(root/'scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('subset,model,n,events,auc,ap,brier,nll,time_nll,time_accuracy,time_mae,reference,nll_delta_low,nll_delta_high,time_delta_low,time_delta_high,accuracy_delta_low,accuracy_delta_high'.split(','))
    for axis in (-1,0,1,2):
        mask=(p[:,1]==axis) if axis!=-1 else np.ones(len(y),bool)
        event=mask&occur
        losses=[]
        for d in (p[:,4]-4,p[:,5]-4):
            print('direct',axis,'predicted',sum(mask&(d<6)),'true events flagged',sum(event&(d<6)),'exact',sum(event&(d==y)))
        for j,name in enumerate(names):
            a=probs[mask,j]
            b=probs[event,j,:6]
            b=b/b.sum(1,keepdims=True)
            risk=1-a[:,6]
            loss=-np.log(a[np.arange(len(a)),y[mask]])
            time=-np.log(b[np.arange(len(b)),y[event]])
            hit=(b.argmax(1)==y[event]).astype(float)
            losses.append((loss,time,hit))
            ref=3 if j>=4 else 1
            ci=[None]*7 if j in (0,1) else [names[ref],*paired(loss-losses[ref][0],mask),*paired(time-losses[ref][1],event),*paired(hit-losses[ref][2],event)]
            row=[axis,name,mask.sum(),event.sum(),roc_auc_score(occur[mask],risk),average_precision_score(occur[mask],risk),
                 np.mean((risk-occur[mask])**2),loss.mean(),time.mean(),hit.mean(),
                 np.mean(abs((b.cumsum(1)>=.5).argmax(1)-y[event])),*ci]
            w.writerow(row)
            if axis in (-1,0):print(name,np.round(row[4:11],4))
# Full state diagnostics require the regenerated legal-square tensors.
if (root/'coefficients.npz').exists():
    from joint_states import read,forecast,N,TOTAL
    q=np.load(root/'coefficients.npz')
    stats=np.zeros((6,11))
    for i in range(N,TOTAL):
        sq,z,c,d=forecast(root,i,[q['c'],q['d']])
        s,m=read(root,i,'test')
        assert np.array_equal(sq,s)
        take=ok[(i-N)*12:(i-N+1)*12]
        actual=m[:,0]
        delta=(m[:,1:]-m[:,0:1]).transpose(1,0,2,3)[take]
        def err(a,b):
            return ((a-b)**2).sum(axis=tuple(j for j in range(a.ndim) if j!=a.ndim-3))
        for k,(truth,pred,base) in enumerate([(actual,c,z[0]),(delta,d[take],(z[1:]-z[:1])[take,None])]):
            stats[:,4*k]+=err(truth[...,1:],pred[...,1:])
            stats[:,4*k+1]+=err(truth[...,1:],base[...,1:])
            stats[:,4*k+2]+=err(truth[...,:1],pred[...,:1])
            stats[:,4*k+3]+=err(truth[...,:1],base[...,:1])
        w0=actual[:,:,0].argmax(1)
        stats[:,8]+=w0==c[:,:,0].argmax(1)
        stats[:,9]+=w0==z[0,:,0].argmax()
        stats[:,10]+=1
    rel=np.sqrt(stats[:,0:8:2]/stats[:,1:8:2])
    table=np.column_stack([np.arange(4,10),rel,stats[:,8:10]/stats[:,10:]])
    print('trajectory ratios and winner accuracies',np.round(table,4))
    np.savetxt(root/'trajectories.csv',table,fmt='%.9g',delimiter=',',comments='',
               header='step,clean_spin_ratio,clean_centered_score_ratio,delta_spin_ratio,delta_centered_score_ratio,winner_accuracy,static_winner_accuracy')
# Extra paired contrasts for the trajectory ablations and the old snapshot.
with open(root/'contrasts.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['model','reference','metric','difference','low','high'])
    b=probs[occur,:,:6]
    b=b/b.sum(2,keepdims=True)
    hit=(b.argmax(2)==y[occur,None]).astype(float)
    logloss=-np.log(b[np.arange(len(b)),:,y[occur]])
    for j in [1,3,5,6,8]:
        for metric,arr in [('accuracy',hit),('time_nll',logloss)]:
            v=arr[:,4]-arr[:,j]
            w.writerow([names[4],names[j],metric,v.mean(),*paired(v,occur)])
