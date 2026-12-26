"""Select axes with no post-cut inputs."""
import sys
import numpy as np
rng=np.random.default_rng(12897)
with open(sys.argv[1]) as src,open(sys.argv[2],'w') as dst:
    for i in range(int(sys.argv[3]) if len(sys.argv)>3 else 1124):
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
    assert not src.read().strip()
