"""Validate the three offline passes and reproduce Section 16 tables."""
import csv, gzip, sys
from pathlib import Path
import numpy as np
root=Path(sys.argv[1])
def read(p):
    if p.exists():
        f=p.open()
    else:
        f=gzip.open(str(p)+'.gz','rt')
    with f:
        return list(csv.DictReader(f))
def write(name,fields,rows):
    with (root/(name+'.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields.split())
        w.writerows(rows)
audit=read(root/'audit.csv')
prev=read(root/'previous.csv')
bounds=read(root/'bounds.csv')
old=read(Path(__file__).resolve().parents[1]/'results'/'fiber'/'trials.csv')
ref={(int(x['id']),x['method']):x for x in old
     if float(x['radius'])==.5 and int(x['sign'])==-1}
ids=list(range(2404,3172))
full=[i for i in ids if not int(ref[i,'current_target']['nullity'])]
free=[i for i in ids if i not in full]
assert len(full)==335 and len(prev)==433
data={}
checks=[]
for x in audit+prev:
    i,method,b=int(x['id']),x['method'],int(x['bits'])
    assert (i,method,b) not in data and 0<=float(x['norm'])<=.50000001
    data[i,method,b]=x
    assert int(x['nullity'])==int(ref[i,'current_target']['nullity'])
    assert np.isfinite([float(z) for k,z in x.items() if k!='method']).all()
    if method in ('current_target','endpoint_target','corrected'):
        z=ref[i,method]
        assert int(x['keep'])==int(z['keep']) and int(x['flip'])==int(z['mid'])
        checks.append([abs(float(x[k])-float(z[k])) for k in ('drift','min_mid')])
print('replay checks',len(checks),'largest discrepancies',np.max(checks,axis=0))
assert np.max(checks)<1e-4
assert len(audit)==768*18+433
print('ties and solver failures',sum(int(x['tie']) for x in audit+prev),sum(int(x['failure']) for x in audit))
def success(x,b):
    return int(x['keep'])*int(x['flip'])*int(int(x['separate'])>b)
groups={'full':full,'kernel':free}
fixed=['current_target','gap','weakest']
adaptive=['ridge','symmetric','symmetric_repair','cell','cell_repair']
def get(keys,name,b):
    return [data[i,name,b if name in adaptive else -1] for i in keys]
rng=np.random.default_rng(16251)
def ci(d):
    d=np.asarray(d)
    draws=d[rng.integers(len(d),size=(5000,len(d)))].mean(1)
    return np.round([d.mean(),*np.quantile(draws,[.025,.975])],6)
summary=[]
pairs=[]
for group,keys in groups.items():
    for b in (2,5,8):
        methods=fixed+adaptive+(['endpoint_target','corrected'] if group=='kernel' else [])
        rates={}
        for name in methods:
            trials=get(keys,name,b)
            rates[name]=np.array([success(x,b) for x in trials])
            n=len(keys)
            summary.append([group,b,name,n,sum(int(x['keep'])*int(x['flip']) for x in trials),
                            sum(int(x['separate'])>b for x in trials),rates[name].sum(),
                            sum(int(x['keep'])*int(x['target'])*(int(x['separate'])>b) for x in trials),
                            round(np.mean([float(x['norm']) for x in trials]),6),
                            round(np.mean([int(x['repair_calls']) for x in trials]),3),
                            sum(int(x['failure']) for x in trials)])
        for name in methods:
            if name=='cell_repair': continue
            d=rates['cell_repair']-rates[name]
            pairs.append([group,b,name,sum(d>0),sum(d<0),*ci(d)])
write('comparison','group bits method boards hidden same_code joint targeted_joint mean_norm extra_eval failures',summary)
write('paired','group bits against wins losses delta low high',pairs)
# Hold interventions fixed over the precision sweep, unlike the adaptive table.
sweep=[]
for group,keys in groups.items():
    for method in ['cell_repair','symmetric_repair','current_target']+(['corrected'] if group=='kernel' else []):
        g=get(keys,method,2)
        counts=[sum(success(x,p) for x in g) for p in range(17)]
        assert all(a>=b for a,b in zip(counts,counts[1:]))
        sweep.append([group,method,len(g),*counts])
write('fixed','group method boards '+' '.join('b'+str(p) for p in range(17)),sweep)
a={(int(x['id']),int(x['bits'])):x for x in bounds}
assert len(a)==len(bounds)==335*17
spectral=[]
for p in range(17):
    g=[a[i,p] for i in full]
    assert all(float(x['phase'])<=float(x['box'])+1e-7 and
               float(x['box'])<=float(x['spectral'])+1e-7 for x in g)
    spectral.append([p,len(g),sum(int(x['quantized_rank'])==24 for x in g),
                     sum(float(x['operator_error'])<float(x['sigma']) for x in g),
                     *[sum(float(x[k])<1-1e-8 for x in g) for k in ('spectral','box','phase')]])
write('observability','bits boards measured_rank24 perturbation_below_sigma spectral_safe box_safe phase_safe',spectral)
# Identify disagreements between the affine bound and finite nonlinear trials.
diag=[]
for p in (2,5,8):
    for method in fixed+adaptive:
        g=get(full,method,p)
        ok=[float(a[i,p]['phase'])<1-1e-8 for i in full]
        diag.append([p,method,sum(ok),sum(success(x,p) for x,o in zip(g,ok) if o),
                     sum(success(x,p) for x,o in zip(g,ok) if not o)])
write('transfer','bits method affine_safe nonlinear_hits_inside nonlinear_hits_outside',diag)
for x in sorted([x for x in audit if x['method']=='cell_repair' and
                 int(x['nullity'])==0 and success(x,int(x['bits']))],
                key=lambda z:(-int(z['bits']),float(z['min_mid'])))[:2]:
    print(x)
cross=[]
for p in (2,5,8):
    for group in ('rank24','rank_loss'):
        keys=[i for i in full if (int(a[i,p]['quantized_rank'])==24)==(group=='rank24')]
        g=get(keys,'cell_repair',p)
        cross.append([p,group,len(keys),sum(success(x,p) for x in g)])
write('rank_hits','bits measured boards joint',cross)
# Paired sensitivity: remove a board only when either optimization failed.
out=[]
for group,keys in groups.items():
    for b in (2,5,8):
        both=[(x,y) for x,y in zip(get(keys,'cell_repair',b),get(keys,'symmetric_repair',b))
              if not (int(x['failure']) or int(y['failure']))]
        out.append([group,b,len(both),sum(success(x,b) for x,y in both),
                    sum(success(y,b) for x,y in both)])
write('solved','group bits both_solved cell_joint symmetric_joint',out)
