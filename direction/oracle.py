"""Retrospective factor replacement. Reads future states. No alert budget."""
from experiment import *

assert mode=='oracle'
weights=fit()[3]
axes=np.load(cache/f'{tag}_fresh.npz')
rows=[]
order_rows=[]
for j in range(M):
    i=N+j if mars else j
    if mars:
        _,z,c,d=js.forecast(new,i,weights)
        c,d=c[...,0],d[...,0]
        _,future=js.read(new,i,'test')
    else:
        x=hexdata(new,i,True)
        z,future=x[0],x[1:]
        c=(z[0]@weights[0]).T
        d=((z[1:]-z[:1])@weights[1]).transpose(0,2,1)
    ok=eligible(z)
    actual=future[...,0]
    delta=(actual[:,1:]-actual[:,:1])[:,ok].transpose(1,0,2)
    def norm(v):
        return np.linalg.norm(v-v.mean(-1,keepdims=True),axis=-1,keepdims=True)
    y=truth(new,i)[0]
    calls=[]
    for clean in (c,actual[:,0]):
        for amp in (norm(d[ok]),norm(delta)):
            for direction in (axes[str(j)][:,2],unit(delta)):
                flip=(clean+amp*direction).argmax(-1)!=clean.argmax(-1)
                calls.append(np.where(flip,np.arange(1,H+1),H+1).min(1))
    # Exchange ranks, keeping the entire predicted score multiset at each tick.
    rank=c.argsort(axis=1,kind='stable')[:,::-1]
    target=actual[:,0].argsort(axis=1,kind='stable')[:,::-1]
    def crossing(scores):
        different=(scores+d[ok]).argmax(-1)!=scores.argmax(-1)
        return np.where(different,np.arange(1,H+1),H+1).min(1)
    def assign(order,values):
        r=np.empty_like(c)
        np.put_along_axis(r,order,values,axis=1)
        return crossing(r)
    values=np.take_along_axis(c,rank,axis=1)
    real=np.take_along_axis(actual[:,0],target,axis=1)
    order_calls=[crossing(c),assign(rank,real),assign(target,values)]
    for k in (0,1):
        for h in range(H):
            a=rank[h]
            pos=np.flatnonzero(a==target[h,k])[0]
            a[k],a[pos]=a[pos],a[k]
        order_calls.append(assign(rank,values))
    order_calls.append(crossing(actual[:,0]))
    order_rows.append(np.column_stack([y,*order_calls]))
    rows.append(np.column_stack([y,*calls]))
y,*pred=np.vstack(rows).T
with (out/f'{tag}_oracle.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('true_clean,true_norm,true_direction,calls,hits,late_hits,no_event_alerts,class_errors'.split(','))
    for k,p in enumerate(pred):
        hit=(p==y)&(y<=H)
        w.writerow([k>>2,k>>1&1,k&1,sum(p<=H),hit.sum(),sum(hit&(y>1)),sum((p<=H)&(y>H)),sum(p!=y)])
y,*pred=np.vstack(order_rows).T
with (out/f'{tag}_order.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('replacement,calls,hits,late_hits,no_event_alerts,class_errors'.split(','))
    for name,p in zip(['none','values','order','winner','top_two','clean'],pred):
        hit=(p==y)&(y<=H)
        w.writerow([name,sum(p<=H),hit.sum(),sum(hit&(y>1)),sum((p<=H)&(y>H)),sum(p!=y)])
