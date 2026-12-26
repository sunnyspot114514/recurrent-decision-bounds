"""Score fixed probabilities by board, including censored (no event) trials."""
import csv,sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from timing_fit import early,labels
root=Path(sys.argv[1])
fresh=(root/'eligibility.csv').exists()
split,n=(1124,512) if fresh else (768,356)
e=np.loadtxt(root/'eligibility.csv',delimiter=',') if fresh else early(root)[split*12:]
ok=e[:,5]==e[:,6]
y=labels(root/'test.csv',e)[ok]-4
p=np.loadtxt(root/'predictions.csv',delimiter=',',skiprows=1)
assert np.array_equal(p[:,:4],e[ok,:4])
probs=p[:,4:].reshape(len(y),5,7)
assert np.allclose(probs.sum(2),1) and (probs>0).all()
occur=y<6
ids=p[:,0].astype(int)-split
print('events by step',np.bincount(y,minlength=7),'boards',len(set(ids)),len(set(ids[occur])))
rng=np.random.default_rng(1219)
idx=rng.integers(0,n,size=(3000,n))
def paired(v,mask):
    total=np.bincount(ids[mask],weights=v,minlength=n)
    count=np.bincount(ids[mask],minlength=n)
    return np.percentile(total[idx].sum(1)/count[idx].sum(1),[2.5,97.5])
names=['prior','condition','readout','snapshot' if fresh else 'state','combined']
with open(root/'scores.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('subset,model,n,events,auc,ap,brier,nll,time_nll,time_accuracy,time_mae,nll_delta_low,nll_delta_high,time_delta_low,time_delta_high,accuracy_delta_low,accuracy_delta_high'.split(','))
    for axis in (-1,0,1,2):
        mask=(p[:,1]==axis) if axis!=-1 else np.ones(len(y),bool)
        event=mask&occur
        losses=[]
        for j,name in enumerate(names):
            a=probs[mask,j]
            b=probs[event,j,:6]
            b=b/b.sum(1,keepdims=True)
            risk=1-a[:,6]
            loss=-np.log(a[np.arange(len(a)),y[mask]])
            time=-np.log(b[np.arange(len(b)),y[event]])
            hit=(b.argmax(1)==y[event]).astype(float)
            losses.append((loss,time,hit))
            ci=[None]*6 if j<2 else [*paired(loss-losses[1][0],mask),*paired(time-losses[1][1],event),*paired(hit-losses[1][2],event)]
            row=[axis,name,mask.sum(),event.sum(),roc_auc_score(occur[mask],risk),average_precision_score(occur[mask],risk),
                 np.mean((risk-occur[mask])**2),loss.mean(),time.mean(),np.mean(b.argmax(1)==y[event]),
                 np.mean(abs((b.cumsum(1)>=.5).argmax(1)-y[event])),*ci]
            w.writerow(row)
            if axis==-1:print(name,np.round(row[4:11],4))
