"""After ranking only. Check if the cut statistic predicts earlier disagreement."""
from pathlib import Path
import numpy as np
import sys
from active import pressure,read,rows

def run(root,folder):
    meta=np.loadtxt(root/'eligibility.csv',delimiter=',')
    ok=meta[:,5]==meta[:,6]
    a=np.load(folder/'reference.npz')
    assert np.array_equal(a['ids'],meta[ok,:4])
    assert np.array_equal(meta[:,3],np.tile([1,-1],4608))
    assert np.array_equal(meta[::2,:3],meta[1::2,:3])
    y=np.full(len(meta),10)
    y[ok]=np.where(a['truth'][:,:,0]!=a['truth'][:,:,1],np.arange(4,10),10).min(1)
    risk=np.vstack([pressure(read(root,i,'early')[1][0]) for i in range(2404,3172)])
    valid=ok.reshape(768,6,2).all(2)
    r=risk.reshape(768,6,2)
    valid&=r[:,:,0]!=r[:,:,1]
    ordered=np.take_along_axis(y.reshape(768,6,2),(-r).argsort(2),axis=2)
    high,low=ordered.transpose(2,0,1)
    earlier=valid&(high<low)
    later=valid&(low<high)
    rng=np.random.default_rng(701)
    ix=rng.integers(768,size=(3000,768))
    a1=earlier.sum(1)[ix].sum(1)
    a2=later.sum(1)[ix].sum(1)
    rows(folder/'pressure.csv','eligible_pairs,high_first,low_first,tie,share,lo,hi,high_by5,low_by5',
        [[valid.sum(),earlier.sum(),later.sum(),(valid&(high==low)).sum(),
          earlier.sum()/(earlier.sum()+later.sum()),*np.percentile(a1/(a1+a2),[2.5,97.5]),
          (valid&(high<=5)).sum(),(valid&(low<=5)).sum()]])
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
