"""Select 3 early-only probes and one retrospective positive control."""
import csv,sys
import numpy as np
rng=np.random.default_rng(12897)
with open(sys.argv[1]) as src,open(sys.argv[2],'w') as dst,open(sys.argv[3],'w') as out:
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['board','margins','null_dim','expanding_dim','reactive_dim','largest_late_singular','max_pred','min_pred','random_pred','oracle_pred'])
    pred=[]
    for i in range(256):
        G=np.zeros((24,24))
        rows={3:[],9:[]}
        for t in (3,9):
            for j in range(24):
                a,b,k,*row=map(float,next(src).split(','))
                assert (a,b,k)==(i,t,j)
                if t==9 and j==0:
                    margins=np.array(row[1::2])
                    row=row[::2]
                if t==3:
                    G[j,:j+1]=G[:j+1,j]=row[-j-1:]
                    row=row[:-j-1]
                rows[t].append(row)
        A,D=[np.array(r).T for r in rows.values()]
        assert A.shape==D.shape and np.linalg.matrix_rank(A)==len(A)<24
        Q=np.linalg.svd(A,full_matrices=True)[2][len(A):].T
        val,V=np.linalg.eigh(Q.T@G@Q)
        M=Q@V
        Z=M[:,val>1]
        r=rng.normal(size=Q.shape[1])
        late=D@Q
        h,s,v=np.linalg.svd(late,full_matrices=False)
        dirs=np.array([M[:,-1],M[:,0],Q@(r/np.linalg.norm(r)),Q@v[0]])
        assert abs(A@dirs.T).max()<1e-10
        np.savetxt(dst,dirs)
        w.writerow([i,len(A),Q.shape[1],Z.shape[1],sum(np.linalg.svd(D@Z,compute_uv=False)>.01),s[0],*abs(D@dirs.T).max(axis=0)])

        for j,d in enumerate(dirs):
            for radius in (.1,.5,1.):
                delta=radius*(D@d)
                pred.append([i,j,radius,min(margins+delta),min(margins-delta)])
    assert not src.read().strip()
    from pathlib import Path
    np.savetxt(Path(sys.argv[3]).with_name('predictions.csv'),pred,delimiter=',',comments='',header='board,axis,radius,pred_plus,pred_minus',fmt='%.10g')
