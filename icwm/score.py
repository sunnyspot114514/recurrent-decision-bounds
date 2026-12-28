"""Aggregate paired first-change forecasts. Run inside fresh or replay."""
from pathlib import Path
import sys,csv
import numpy as np
def first(m):
    return np.where(m,np.arange(4,10),10).min(1)
def save(name,cols,data):
    with open(name,'w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(cols.split(','))
        w.writerows(data)

if len(sys.argv)>1:
    root=Path(sys.argv[1])
    f=np.loadtxt(root/'forecasts.csv',delimiter=',',skiprows=1)
    p=np.loadtxt(root/'predictions.csv',delimiter=',',skiprows=1)
    early=np.loadtxt(root/'eligibility.csv',delimiter=',')
    ok=early[:,5]==early[:,6]
    raw=np.loadtxt(root/'test.csv',delimiter=',').reshape(-1,6,12,7).transpose(0,2,1,3).reshape(-1,6,7)
    assert (raw[:,:,:4]==early[:,None,:4]).all() and (raw[:,:,4]==np.arange(4,10)).all()
    assert np.array_equal(f[:,:4],p[:,:4]) and np.array_equal(f[:,:4],early[ok,:4])
    np.savez_compressed('reference.npz',ids=p[:,:4],truth=raw[ok,:,5:7].astype(int),
        critical=f[:,4:].reshape(len(f),5,12)[:,2,6:],event=f[:,4:].reshape(len(f),5,12)[:,:3,:6],prob=p[:,12:18],joint=p[:,7])
    Path('prefixes.csv').write_bytes((root/'prefixes.csv').read_bytes())
a=np.load('predictions.npz')
r=np.load('reference.npz')
assert np.array_equal(a['ids'],r['ids'])
ids=a['ids'][:,0].astype(int)-2404
y=first(r['truth'][:,:,0]!=r['truth'][:,:,1])
active=y<10
late=active&(y>=6)
print('N, events, late, by step',len(y),active.sum(),late.sum(),np.bincount(y)[4:])
methods={k:first(a[k]<0) for k in a.files[1:]}
methods['pooled']=first(r['event'][:,0])
methods['segments']=first(r['event'][:,2])
methods['joint']=r['joint'].astype(int)
B=3419
def select(score,timing):
    order=np.argsort(-score,kind='stable')[:B]
    h=np.full(len(y),10)
    h[order]=timing[order]
    return h
for k in a.files[1:]:
    g=a[k]
    methods[k+'_B']=select(-g.min(1),np.where(methods[k]<10,methods[k],4+g.argmin(1)))
crit=r['critical']
seg=methods['segments']
methods['segments_B']=select(np.where(seg<10,1.,-crit.min(1)),np.where(seg<10,seg,4+crit.argmin(1))) if (seg<10).sum()<=B else select(np.where(seg<10,(crit*r['event'][:,2]).max(1),-1),seg)
methods['classifier_B']=select(r['prob'].max(1),r['prob'].argmax(1)+4)
methods['random4_B']=select(np.random.default_rng(901).random(len(y)),np.full(len(y),4))
methods['never']=np.full(len(y),10)
rows=[]
for k,z in methods.items():
    flag=z<10
    hit=(z==y)&active
    rows.append([k,len(y),active.sum(),late.sum(),flag.sum(),(flag&~active).sum(),hit.sum(),(hit&late).sum(),
                 round(hit.sum()/active.sum(),6),round((z==y).mean(),6),*[int((hit&(y==i)).sum()) for i in range(4,10)]])
save('scores.csv','model,n,events,late,alerts,false_alerts,hits,late_hits,recall,accuracy,h4,h5,h6,h7,h8,h9',rows)
save('timing.csv','board,axis,radius,sign,truth,'+','.join(methods),zip(*a['ids'].T,y,*methods.values()))
sample=np.random.default_rng(2912).integers(768,size=(3000,768))
out=[]
for k in ('secant64_B','secant8_B','secant64_phase_B'):
    for b in ('affine'+k[6:],'tangent'+k[6:],'classifier_B','random4_B','segments_B','secant64_B'):
        d=(methods[k]==y).astype(float)-(methods[b]==y)
        for group,m in [('all',active),('late',late)]:
            num=np.bincount(ids[m],weights=d[m],minlength=768)
            den=np.bincount(ids[m],minlength=768)
            dist=num[sample].sum(1)/den[sample].sum(1)
            out.append([k,b,group,int(num.sum()),d[m].mean(),*np.percentile(dist,[2.5,97.5])])
save('paired.csv','model,against,scope,net_hits,delta,lo,hi',out)
# Conditional independence diagnostic. Keep the alerted trials fixed.
# Expected hits under uniform permutation of predicted times per axis/radius/sign.
rows=[]
for k,z in methods.items():
    if not k.endswith('_B'): continue
    for group,m in [('all',active),('late',late)]:
        expected=0.
        for j in np.unique(a['ids'][:,1:],axis=0):
            ix=(a['ids'][:,1:]==j).all(1)&(z<10)
            if ix.sum():
                expected+=sum((ix&m&(y==t)).sum()*(z[ix]==t).mean() for t in range(4,10))
        rows.append([k,group,(m&(z==y)).sum(),expected])
save('timing_null.csv','model,scope,hits,expected_shuffled',rows)
