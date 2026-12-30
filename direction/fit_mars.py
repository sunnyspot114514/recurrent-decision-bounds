"""Rebuild the prior 54-feature classifier design with board-wise cross-fitting."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import joint_states as js
root,dst=map(Path,sys.argv[1:])
stats=js.moments(root)
models=[js.fit(stats,k) for k in range(4)]
np.savez(dst/'maps.npz',clean=models[3][0],response=models[3][1])
for k,(a,b) in enumerate(models[:3]):
    np.savez(dst/f'fold{k}.npz',clean=a,response=b)
