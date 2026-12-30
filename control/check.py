"""Verify selected counts and compare to the previous Mars predictors."""
import csv
from pathlib import Path
import sys
import numpy as np

src,out=map(Path,sys.argv[1:3])
for tag in ['mars','s7','s8']:
    p=np.load(out/(tag+'.npz'))
    names=list(p['names'])
    pred=p['pred']
    rows=list(csv.DictReader((out/(tag+'_scores.csv')).open()))
    k=int(rows[0]['budget'])
    H=p['mat'].shape[-1]
    for key in ['bal'+str(H),'obs'+str(H)]:
        idx=names.index(key)
        assert np.array_equal(pred[:,idx,1:3],pred[:,0,1:3])
        assert np.allclose(pred[:,idx,0],pred[:,0,0],atol=1e-8)
    board=np.loadtxt(out/(tag+'_boards.csv'),delimiter=',',skiprows=1,dtype=int)
    for j,row in enumerate(rows):
        assert board[:,j+3].sum()==int(row['hits'])
        assert board[:,1].sum()==int(row['events'])
        assert board[:,2].sum()==int(row['recovered'])
    print(tag,'ok')

a=np.load(src/'locked.npy')
names=list(np.load(src/'operators.npz')['names'])
e=np.loadtxt(src/'early.csv',delimiter=',',usecols=range(7))[-9216:]
ok=e[:,5]==e[:,6]
assert np.array_equal(np.flatnonzero(ok),12*(a[:,0]-2404)+a[:,1])
ref=np.loadtxt(src/'test.csv',delimiter=',').reshape(-1,6,12,7)
ref=ref.transpose(0,2,1,3).reshape(-1,6,7)[ok]
y=np.where(ref[:,:,5]!=ref[:,:,6],np.arange(1,7),7).min(1)
recovered=(y<=6)&(ref[:,-1,5]==ref[:,-1,6])
pack=np.load(out/'mars.npz')
assert len(pack['pred'])==len(y)
z=np.loadtxt(src/'predictions.csv',delimiter=',',skiprows=1)
assert np.array_equal(z[:,:4],e[ok,:4])
b=np.loadtxt(out/'mars_boards.csv',delimiter=',',skiprows=1)
assert np.array_equal(np.bincount(a[:,0].astype(int)-2404,weights=y<=6,minlength=768),b[:,1])
methods={name:(a[:,2+j]-3,a[:,2+len(names)+j]) for j,name in enumerate(names)}
methods['classifier']=(1+z[:,12:18].argmax(1),z[:,12:18].max(1))
for j,name in enumerate(pack['names']):
    methods['cut_'+name]=(pack['pred'][:,j,1],pack['pred'][:,j,0])
old={r['method']:int(r['matched_hits']) for r in csv.DictReader((src/'scores.csv').open()) if r['matched_hits']}
with (out/'mars_comparison.csv').open('w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow('method,hits,no_event,recovered_hits,after_first_tick'.split(','))
    for name,(t,risk) in methods.items():
        idx=np.argsort(-risk,kind='stable')[:2389]
        hit=(t[idx]==y[idx])&(y[idx]<=6)
        if name in old: assert hit.sum()==old[name]
        if name.startswith('cut_'):
            assert hit.sum()==b[:,3+list(pack['names']).index(name[4:])].sum()
        w.writerow([name,hit.sum(),sum(y[idx]==7),sum(hit&recovered[idx]),sum(hit&(y[idx]>1))])
