"""Aggregate by board, never treating steps as independent samples."""
from pathlib import Path
import numpy as np
import csv
root=Path(__file__).resolve().parents[1]/'results/internal'
spec=np.genfromtxt(root/'spectrum.csv',delimiter=',',names=True)
assert len(spec)==256
print('null count',np.percentile(spec['contracting_null_modes'],[0,25,50,75,100]))
with open(root/'summary.csv','w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['dim','radius','axis','boards','median_gain_1','median_gain_3','median_gain_9','contracted_9','median_gap_sensitivity','flips','trials'])
    for dim,file,n,axes in [(4,'probes',1124,['gap','null1','null2','null3']),(24,'modes',256,['gap','min_null','max_null','random_null'])]:
        x=np.genfromtxt(root/(file+'.csv'),delimiter=',',names=True,dtype=None,encoding='utf8')
        assert len(x)==n*80
        for r in [.1,1.]:
            end={}
            for axis in axes:
                s=x[(x['radius']==r)&(x['axis']==axis)].reshape(n,10)
                assert (s['board']==np.arange(n)[:,None]).all() and (s['t']==np.arange(10)).all()
                assert (s['gain'][:,0]==1).all() and np.isfinite(s['gain']).all()
                a=s[:,-1]
                end[axis]=a['gain']
                row=[dim,r,axis,n,*np.median(s['gain'][:,[1,3,9]],axis=0),sum(a['gain']<1),np.median(a['gap_sensitivity']),sum(a['flips']),2*n]
                w.writerow(row)
                print(' '.join(map(str,row)))
                if dim==24 and r==.1 and axis!='random_null':
                    expected=spec['gap_gain' if axis=='gap' else axis]
                    print('median relative deviation',np.median(abs(a['gain']/expected-1)))
            if dim==24:
                print('joint',sum((end['gap']>1)&(end['min_null']<1)&(end['max_null']>1)))
