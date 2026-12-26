"""Paired, board-resampled first-crossing comparisons with explicit no-event treatment."""
import csv,sys
from pathlib import Path
import numpy as np
from timing_fit import labels
root=Path(sys.argv[1])
e=np.loadtxt(root/'eligibility.csv',delimiter=',')
assert e.shape==(768*12,7)
keep=e[:,5]==e[:,6]
y=labels(root/'test.csv',e)[keep]
with open(root/'predictions.csv') as src:
    names=next(src).strip().split(',')[4:12]
    p=np.loadtxt(src,delimiter=',')
assert np.array_equal(p[:,:4],e[keep,:4])
assert np.isfinite(p).all() and np.allclose(p[:,12:].sum(1),1)
assert np.isin(p[:,4:12],range(4,11)).all()
occ=y<10
mode=p[:,12:18].argmax(1)+4
pred=dict(zip(names,p[:,4:12].T))
pred['classifier50']=np.where(p[:,-1]<.5,mode,10)
pred['conditional']=mode
ids=p[:,0].astype(int)-2404
rng=np.random.default_rng(1219)
idx=rng.integers(0,768,(3000,768))
print('event counts',np.bincount(y)[4:],'boards',len(set(ids)))
def interval(d,mask):
    total=np.bincount(ids[mask],weights=d[mask],minlength=768)
    count=np.bincount(ids[mask],minlength=768)
    return np.percentile(total[idx].sum(1)/count[idx].sum(1),[2.5,97.5])
pairs=[('joint2','joint1'),('block2','joint1'),('frozen2','frozen1'),('frozen2_small','frozen1'),
       ('clean2','clean1'),('conditional','joint2'),('conditional','block2'),('classifier50','joint2')]
with open(root/'scores.csv','w') as f,open(root/'contrasts.csv','w') as g:
    w=csv.writer(f,lineterminator='\n')
    c=csv.writer(g,lineterminator='\n')
    w.writerow('subset,method,n,events,exact,step_hit,alerts,tp,fp,fn,precision,recall,seven_accuracy'.split(','))
    c.writerow('subset,method,reference,net_exact,gained,lost,hit_delta,low,high'.split(','))
    for group,mask in [('all',np.ones(len(p),bool)),('small',p[:,2]==.5),('large',p[:,2]==1),
                       ('max',p[:,1]==0),('min',p[:,1]==1),('random',p[:,1]==2)]:
        event=mask&occ
        for name,a in pred.items():
            flag=mask&(a<10)
            hits=(event&(a==y)).sum()
            tp=(flag&event).sum()
            det=[flag.sum(),tp,flag.sum()-tp,event.sum()-tp,tp/max(1,flag.sum()),tp/event.sum(),(a[mask]==y[mask]).mean()]
            if name=='conditional':det=[None]*7
            w.writerow([group,name,mask.sum(),event.sum(),hits,hits/event.sum(),*det])
        for a,b in pairs:
            d=(pred[a]==y).astype(int)-(pred[b]==y).astype(int)
            v=d[event]
            c.writerow([group,a,b,v.sum(),(v==1).sum(),(v==-1).sum(),v.mean(),*interval(d,event)])

# Post-hoc equal-budget comparison. Ranks use forecasts only. No test labels set the budget.
with open(root/'budget.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('direct,selection,alerts,exact,step_hit,tp,fp,fn,seven_accuracy,hit_delta,low,high'.split(','))
    for name in names:
        b=pred[name]
        budget=int((b<10).sum())
        for selection,confidence in [('direct',None),('max_step',p[:,12:18].max(axis=1)),('risk',1-p[:,-1])]:
            if confidence is None:
                a=b
            else:
                pick=np.argsort(-confidence,kind='stable')[:budget]
                a=np.full(len(y),10)
                a[pick]=mode[pick]
            d=(a==y).astype(int)-(b==y).astype(int)
            hits=(occ&(a==y)).sum()
            tp=((a<10)&occ).sum()
            w.writerow([name,selection,budget,hits,hits/occ.sum(),tp,budget-tp,occ.sum()-tp,
                        (a==y).mean(),d[occ].mean(),*interval(d,occ)])
with open(root/'transitions.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('method,reference,shared_alerts,retimed_net,new_alerts,new_exact,retired_alerts,retired_exact'.split(','))
    for a,b in pairs[:5]:
        shared=(pred[a]<10)&(pred[b]<10)
        new=(pred[a]<10)&(pred[b]==10)
        retired=(pred[a]==10)&(pred[b]<10)
        delta=(pred[a]==y).astype(int)-(pred[b]==y).astype(int)
        w.writerow([a,b,shared.sum(),delta[shared].sum(),new.sum(),(new&(pred[a]==y)).sum(),
                    retired.sum(),(retired&(pred[b]==y)).sum()])
