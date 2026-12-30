"""Reproduce earlier out-of-sample probabilities, without accessing outcomes."""
import numpy as np
import sys
destination=sys.argv.pop()
from model import archive,tag
from pathlib import Path
prev=np.load(Path(destination)/(tag+'_fresh.npz'))['p']
err=np.abs(np.load(archive)['p'][:3]-prev[[0,1,4]]).max()
print(tag,err)
assert err<1e-6
