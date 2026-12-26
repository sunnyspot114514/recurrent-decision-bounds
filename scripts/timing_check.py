"""Verify the board split, early-only filtering, endpoints and paired event counts."""
import csv
from pathlib import Path
import numpy as np
from check import play
from timing_fit import labels
base=Path(__file__).resolve().parents[1]
def canonical(s):
    def sym(p,k):
        x,y=p
        if k&1:x,y=y,x
        return (7-x if k&2 else x,7-y if k&4 else y)
    return min(tuple(tuple(sorted(sym(p,k) for p in color)) for color in s) for k in range(8))
def prefixes(path):
    with path.open() as f:return [r['prefix'] for r in csv.DictReader(f)]
seq=prefixes(base/'results/snapshot/prefixes.csv')
assert seq[:1124]==prefixes(base/'mars/policy.csv') and len(seq)==1636
if (base/'results/operator/prefixes.csv').exists():
    op=prefixes(base/'results/operator/prefixes.csv')
    assert seq==op[:1636] and len(op)==2404
    seq=op
if (base/'results/joint/prefixes.csv').exists():
    joint=prefixes(base/'results/joint/prefixes.csv')
    assert seq==joint[:2404] and len(joint)==3172
    seq=joint
has_quad=(base/'results/quadratic/prefixes.csv').exists()
if has_quad:
    quad=prefixes(base/'results/quadratic/prefixes.csv')
    assert quad[:2404]==seq[:2404] and len(quad)==3172 and len(seq)==3172
    seq+=quad[2404:]
has_horizon=(base/'results/horizon/prefixes.csv').exists()
if has_horizon:
    hz=prefixes(base/'results/horizon/prefixes.csv')
    assert hz[:2404]==seq[:2404] and len(hz)==3172 and len(seq)==3940
    seq+=hz[2404:]
has_structured=(base/'results/structured/prefixes.csv').exists()
if has_structured:
    st=prefixes(base/'results/structured/prefixes.csv')
    assert st[:2404]==seq[:2404] and len(st)==3172 and len(seq)==4708
    seq+=st[2404:]
has_crossing=(base/'results/crossing/prefixes.csv').exists()
if has_crossing:
    cr=prefixes(base/'results/crossing/prefixes.csv')
    assert cr[:2404]==seq[:2404] and len(cr)==3172 and len(seq)==5476
    seq+=cr[2404:]
seen=set()
for i,prefix in enumerate(seq):
    s=({(3,4),(4,3)},{(3,3),(4,4)})
    for j in range(0,32,2):s=play(s,prefix[j:j+2])
    key=canonical(s)
    if i>=1124:assert key not in seen
    seen.add(key)
for key in ['timing','snapshot']+(['operator'] if len(seq)>=2404 else [])+(['joint'] if len(seq)>=3172 else [])+(['quadratic'] if has_quad else [])+(['horizon'] if has_horizon else [])+(['structured'] if has_structured else [])+(['crossing'] if has_crossing else []):
    root=base/'results'/key
    e=np.loadtxt(root/('early.csv' if key=='timing' else 'eligibility.csv'),delimiter=',')
    if key=='timing':e=e[e[:,0]>=768]
    mask=e[:,5]==e[:,6]
    y=labels(root/'test.csv',e)[mask]
    pred=np.loadtxt(root/('forecasts.csv' if key in ('horizon','structured') else 'predictions.csv'),delimiter=',',skiprows=1)
    assert np.array_equal(e[mask,:4],pred[:,:4])
    raw=np.loadtxt(root/'test.csv',delimiter=',').reshape(-1,6,12,7)
    flags=(raw[:,:,:,5]!=raw[:,:,:,6]).transpose(0,2,1).reshape(-1,6)[mask]
    assert np.array_equal(np.where(flags.any(1),4+flags.argmax(1),10),y)
    print(key,'first counts',np.bincount(y)[4:],'early transient only',sum((y<10)&~flags[:,5]))
    print('by axis',[(int(sum((pred[:,1]==a)&(y<10))),int(sum(pred[:,1]==a))) for a in range(3)])
