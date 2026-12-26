"""Estimate the restricted update 2 -> 3, then freeze it for six forecast horizons."""
from pathlib import Path
import numpy as np
import sys
root=Path(sys.argv[1])
rng=np.random.default_rng(12897)
features=[]
probes=[]
with open(root/'gram') as src,open(root/'vectors','w') as dst:
    for i in range(int(sys.argv[2]) if len(sys.argv)>2 else 2404):
        G=np.zeros((24,24))
        rows=[]
        for j in range(24):
            a,k,*row=map(float,next(src).split(','))
            assert (a,k)==(i,j)
            G[j,:j+1]=G[:j+1,j]=row[-j-1:]
            rows.append(row[:-j-1])
        A=np.array(rows).T
        assert np.linalg.matrix_rank(A)==len(A)<24
        Q=np.linalg.svd(A,full_matrices=True)[2][len(A):].T
        val,V=np.linalg.eigh(Q.T@G@Q)
        M=Q@V
        r=rng.normal(size=Q.shape[1])
        dirs=np.array([M[:,-1],M[:,0],Q@(r/np.linalg.norm(r))])
        assert abs(A@dirs.T).max()<1e-10
        np.savetxt(dst,dirs)
        gram=np.array([list(map(float,next(src).split(','))) for _ in range(24)])
        assert (gram[:,0]==i).all() and (gram[:,1]==np.arange(24)).all()
        H,C=gram[:,2:26],gram[:,26:]
        board,*m=map(float,next(src).split(','))
        m=np.array(m)
        assert board==i and len(m)==len(A) and m.min()>0
        # X and Y are paired spin derivatives at t=2,3. K = X^+ Y.
        assert np.linalg.eigvalsh(H).min()>1e-8
        K=np.linalg.solve(H,C)
        for d in dirs:
            norm2=d@H@d
            norm3=d@G@d
            residual=1-(K@d)@H@(K@d)/norm3
            assert -1e-6<residual<1.000001
            f=[np.sqrt(norm3/norm2),d@C@d/np.sqrt(norm2*norm3),residual]
            x=d
            for _ in range(6):
                x=K@x
                if i>=2404 and len(sys.argv)>3:probes.append(x)
                u=A@x
                f.extend([np.sqrt(x@G@x),np.max(abs(u)),np.max(-u/m),np.max(u/m)])
            features.append(f)
    assert not src.read().strip()
np.save(root/'features.npy',np.array(features))
if probes:np.savetxt(root/'projected',probes)
