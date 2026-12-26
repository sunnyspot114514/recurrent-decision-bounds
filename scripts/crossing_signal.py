"""Signed distance to an agreement change, in per-world margin units."""
import numpy as np

def signal(scores):
    # time x (clean + probes) x legal moves
    top=np.partition(scores,-2,axis=-1)
    first,second=top[...,-1:],top[...,-2:-1]
    margins=scores-np.where(scores==first,second,first)
    return np.minimum(margins[:,:1],margins[:,1:]).max(-1).T

def features(g):
    speed=-np.diff(g,axis=1)
    bend=np.diff(speed,axis=1)
    crosses=(g[:,:-1]>=0)&(g[:,1:]<0)
    phase=np.divide(g[:,:-1],speed,out=np.zeros_like(speed),where=crosses)
    return [g,np.hstack([np.abs(speed),np.maximum(speed,0),crosses,phase]),
            np.hstack([np.abs(bend),np.maximum(bend,0)])]
