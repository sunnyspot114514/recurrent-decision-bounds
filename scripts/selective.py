"""Compute the minimum and maximum terminal gain on the gap-null space."""
import sys,csv
import numpy as np
rng=np.random.default_rng(2123)
with open(sys.argv[1]) as src,open(sys.argv[2],'w') as dst,open(sys.argv[3],'w') as res:
    w=csv.writer(res,lineterminator='\n')
    w.writerow(['board','gap_gain','min_null','max_null','contracting_null_modes','gradient_norm','isotropic_rms','gap_over_rms','full_contracting','null_rms'])
    for i in range(256):
        G=np.zeros((24,24))
        g=np.zeros(24)
        for j in range(24):
            a,b,g[j],*row=map(float,next(src).split(','))
            assert (a,b,len(row))==(i,j,j+1)
            G[j,:j+1]=G[:j+1,j]=row
        u=g/np.linalg.norm(g)
        Q=np.linalg.qr(u[:,None],mode='complete')[0][:,1:]
        val,B=np.linalg.eigh(Q.T@G@Q)
        assert val[0]>0
        z=rng.normal(size=23)
        V=np.array([u,Q@B[:,0],Q@B[:,-1],Q@(z/np.linalg.norm(z))])
        assert abs(V[1:]@u).max()<1e-12
        np.savetxt(dst,V)
        w.writerow([i,np.sqrt(u@G@u),np.sqrt(val[0]),np.sqrt(val[-1]),sum(val<1),np.linalg.norm(g),np.sqrt(np.trace(G)/24),np.sqrt((u@G@u)*24/np.trace(G)),sum(np.linalg.eigvalsh(G)<1),np.sqrt(val.mean())])
    assert not src.read().strip()
