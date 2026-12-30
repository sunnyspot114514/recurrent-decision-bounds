"""Score fixed predictions. Only this pass reads the new suffixes."""
import csv
import sys
destination=sys.argv.pop()
from model import *

assert mode=='evaluate'
dest=Path(destination)
dest.mkdir(parents=True,exist_ok=True)
pack=np.load(archive)
ys=[]; hs=[]; boards=[]; diagnostics=[]
for j in range(M):
    i=start+j
    y,h,_=ex.truth(new,i)
    ys.extend(y); hs.extend(h); boards.extend([j]*len(y))
    q=future(new,i)
    z=js.read(new,i,'early')[1][0] if mars else ex.hexdata(new,i)[0]
    ok=ex.eligible(z)
    top,pair,gaps,point=[pack[key+str(j)] for key in ('top','pair','gap','point')]
    actual=np.argsort(-q[:,0],axis=-1,kind='stable')[:,:2]
    t=np.arange(H)
    g=q[t,0,actual[:,0]]-q[t,0,actual[:,1]]
    correct=(pair==actual).all(-1)
    # Most frequent ordered pair, with a deterministic tie rule.
    codes=pair[...,0]*q.shape[-1]+pair[...,1]
    modal=np.array([np.bincount(a).argmax() for a in codes.T])
    truecode=actual[:,0]*q.shape[-1]+actual[:,1]
    for k in t:
        changed=q[k,1:][ok].argmax(-1)[y==k+1]
        covered=np.isin(changed,top[k])&(actual[k,0] in top[k])
        diagnostics.append([k+1,int(actual[k,0] in top[k]),int(np.isin(actual[k],top[k]).all()),
            int(np.array_equal(top[k,:2],actual[k])),int(modal[k]==truecode[k]),
            correct[:,k].mean(),abs(point[k]-g[k]),abs(np.median(gaps[:,k])-g[k]),
            len(changed),sum(covered),sum(changed==actual[k,1])])
y,h,ids=map(np.asarray,(ys,hs,boards))
event=y<=H
late=event&(y>1)
budget=2389 if mars else len(y)//4


def save(key,header,rows):
    with (dest/f'{tag}_{key}.csv').open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split(','))
        w.writerows(rows)


a=np.array(diagnostics)
rows=[]
for k in range(H+1):
    block=a if k==0 else a[a[:,0]==k]
    rows.append([k,len(block),*np.round(block[:,1:8].mean(0),7),*block[:,8:].sum(0).astype(int)])
save('boundary','horizon,boards_ticks,winner_covered,pair_covered,point_pair_accuracy,modal_pair_accuracy,true_pair_mass,point_gap_mae,scenario_gap_mae,events,both_winners_covered,actual_runner_won',rows)

scores=[]; hits=[]; losses=[]
for name,p in zip(names,pack['p']):
    assert len(p)==len(y) and np.allclose(p.sum(1),1)
    risk=p[:,:H].max(1)
    pick=np.zeros(len(y),bool)
    pick[np.argsort(-risk,kind='stable')[:budget]]=True
    hit=pick&(p[:,:H].argmax(1)+1==y)
    loss=-np.log(p[np.arange(len(y)),y-1])
    scores.append([name,len(y),event.sum(),late.sum(),h.sum(),budget,hit.sum(),
                   sum(hit&late),sum(hit&h),sum(pick&~event),round(loss.mean(),7)])
    hits.append(hit.astype(int)); losses.append(loss)
save('scores','method,eligible,events,late,recovered,budget,hits,late_hits,recovered_hits,no_event_alerts,nll',scores)
weights=np.random.default_rng(35199).multinomial(M,np.ones(M)/M,5000)
def contrast(a,b,den):
    by=lambda z:np.bincount(ids,weights=z,minlength=M)
    v=by(a-b)
    n=by(den)
    vals=(weights@v)/(weights@n)
    return np.round([v.sum()/n.sum(),*np.percentile(vals,[2.5,97.5])],7)
rows=[]
for k,name in enumerate(names[:-1]):
    for metric,values,den in [('recall',hits,event),('late_recall',[v*late for v in hits],late),
                              ('nll',losses,np.ones(len(y)))]:
        rows.append([name,metric,*contrast(values[-1],values[k],den)])
save('paired','joint_minus,metric,delta,lo,hi',rows)

# Post-hoc decomposition. Freeze the previous list and replace just the clock.
def choice(p):
    pp=p[:,:H]
    mask=np.zeros(len(p),bool)
    mask[np.argsort(-pp.max(1),kind='stable')[:budget]]=True
    return mask,pp.argmax(1)+1

base,oldtime=choice(pack['p'][0])
rows=[]
for name,p in zip(names,pack['p']):
    selected,clock=choice(p)
    for label,targets in [('all',event),('late',late)]:
        exact=lambda mask,t: (mask&(t==y)&targets).astype(int)
        ref=exact(base,oldtime)
        fixed=exact(base,clock)
        rows.append([name,label,sum(base&targets),sum(selected&targets),sum(ref),
                     sum(fixed),sum(exact(selected,oldtime)),sum(exact(selected,clock)),
                     *contrast(fixed,ref,targets)])
save('timing','method,subset,previous_list_events,new_list_events,previous_hits,clock_only_hits,list_only_hits,both_hits,clock_recall_delta,lo,hi',rows)
