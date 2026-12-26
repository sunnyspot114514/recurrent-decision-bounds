import csv
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'results/return'
def load(name):
    return np.genfromtxt(root/(name+'.csv'),names=True,delimiter=',')
s=load('selection')
x=load('replay').reshape(256,2,4,3)
assert (x['board']==np.arange(256)[:,None,None,None]).all()
assert (x['t']==np.array([3,9])[None,:,None,None]).all()
assert (x['axis']==np.arange(4)[None,None,:,None]).all()
assert (x['radius']==[.1,.5,1]).all()
assert np.isfinite(x.view(float)).all()
assert (x['margin']>0).all()
for k in ('null_dim','expanding_dim','reactive_dim'):print(k,np.percentile(s[k],[0,50,100]))
print('same clean winner',sum(x[:,0,0,0]['winner']==x[:,1,0,0]['winner']))
with open(root/'summary.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['axis','radius','median_gain3','median_sensitivity3','median_sensitivity9','early_flips','late_flips','delayed_signs','delayed_boards','expanded_delayed_boards','same_clean_expanded_delayed','expanded_boards','both_early_stable_late_flip'])
    for j,name in enumerate(('max','min','random','oracle')):
        for k,r in enumerate((.1,.5,1)):
            a,b=x[:,0,j,k],x[:,1,j,k]
            def flip(y):
                return np.column_stack([y[q]!=y['winner'] for q in ('plus','minus')])
            e,l=flip(a),flip(b)
            delayed=(~e&l).any(1)
            expanded=a['gain']>1
            same=a['winner']==b['winner']
            strict=(~e.any(1))&l.any(1)
            row=[name,r,np.median(a['gain']),np.median(a['sensitivity']),np.median(b['sensitivity']),e.sum(),l.sum(),(~e&l).sum(),delayed.sum(),(expanded&delayed).sum(),(same&expanded&delayed).sum(),expanded.sum(),strict.sum()]
            print(*row)
            w.writerow(row)
pred=load('predictions').reshape(256,4,3)
assert np.array_equal(pred['board'],x[:,1]['board'])
assert np.array_equal(pred['axis'],x[:,1]['axis'])
assert np.array_equal(pred['radius'],x[:,1]['radius'])
with open(root/'forecast.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['axis','radius','eligible_signs','true_positive','false_positive','false_negative','true_negative'])
    for j,name in enumerate(('max','min','random','oracle')):
        for k,r in enumerate((.1,.5,1)):
            a,b=x[:,0,j,k],x[:,1,j,k]
            eligible=~flip(a)
            obs=flip(b)
            est=np.column_stack([pred[:,j,k][q]<0 for q in ('pred_plus','pred_minus')])
            row=[name,r,eligible.sum(),*((eligible&(obs==o)&(est==p)).sum() for o,p in [(1,1),(0,1),(1,0),(0,0)])]
            assert sum(row[3:])==row[2]
            w.writerow(row)
