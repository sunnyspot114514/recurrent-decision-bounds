"""Observed finite-amplitude transients. Uses test suffixes only after locking."""
from audit import *

pack=np.load(dst/(tag+'.npz'))
s=pack['s']
m=pack['mat'][0]
trials=[]
for i in range(N,TOTAL):
    x=board(i)
    if x.shape[1]==1: continue
    y,recovered=labels(x)
    d=(x[:,1:]-x[:,:1])/s
    energy=np.linalg.norm(d,axis=(2,3))
    # Scalar policy response with the common score shift removed.
    u=d[...,0]-d[...,0].mean(-1,keepdims=True)
    yhat=d[0]@m
    yhat-=yhat.mean(1,keepdims=True)
    actual=np.linalg.norm(u[1:],axis=2).T
    pred=np.linalg.norm(yhat,axis=1)
    for j in range(len(y)):
        if energy[0,j]==0: continue
        ratio=energy[1:,j]/energy[0,j]
        trials.append([int(y[j]<=H),int(recovered[j]),max(ratio),ratio[-1],
                       max(actual[j])/energy[0,j],max(pred[j])/energy[0,j],
                       int(actual[j,:-1].max()>actual[j,-1])])
a=np.array(trials)
rows=[]
for name,mask in [('all',a[:,0]>=0),('no_change',a[:,0]==0),
                  ('recovered',a[:,1]==1),('persistent',a[:,0]>a[:,1])]:
    b=a[mask]
    if not len(b): continue
    rows.append([name,len(b),sum(b[:,2]>1),sum((b[:,2]>1)&(b[:,3]<1)),
                 int(b[:,6].sum()),*np.median(b[:,2:6],axis=0)])
table('observed','class,trials,peak_gt_one,peak_gt_one_end_lt_one,score_peak_before_end,median_peak,median_end,median_score_peak,median_predicted_score_peak',rows)
