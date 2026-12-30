"""Retrospective test of a norm-only explanation at the first true crossing."""
from audit import *

s=np.load(dst/(tag+'.npz'))['s']
stats=[]
witness=[]
for i in range(N,TOTAL):
    x=board(i)
    y,recover=labels(x)
    clean=x[:,0,:,0]
    winner=clean.argmax(1)
    runner=np.sort(clean,axis=1)[:,-2]
    margin=clean.max(1)-runner
    for j,t in enumerate(y):
        if t>H: continue
        delta=(x[:,j+1]-x[:,0])/s
        total=np.linalg.norm(delta,axis=(1,2))
        u=delta[...,0]
        amp=np.linalg.norm(u,axis=1)
        assert margin[t]<=np.sqrt(2)*amp[t]+1e-10
        b=x[t,j+1,:,0].argmax()
        w=winner[t]
        assert u[t,b]-u[t,w]>=clean[t,w]-clean[t,b]-1e-10
        # Track the same pair, even if b was far down the initial ranking.
        gap0=clean[0,w]-clean[0,b]
        gapt=clean[t,w]-clean[t,b]
        fixed=(winner[0]==w and gapt>=gap0 and amp[t]<amp[0])
        if fixed:
            loss=u[:,b]-u[:,w]
            assert loss[t]>=gapt-1e-10 and loss[0]<=gap0+1e-10
            witness.append([i-N,j,t,int(recover[j]),gap0,gapt,loss[0],loss[t],amp[0],amp[t]])
        stats.append([recover[j],(np.diff(total)<0).all(),amp[t]<amp[0],
                      margin[t]<margin[0],winner[t]!=winner[0],
                      amp[t]<amp[0] and margin[t]>=margin[0],
                      margin[t]==0, total[t]<total[0] and amp[t]<amp[0],fixed])
a=np.asarray(stats,int)
table('boundary','group,events,strictly_decreasing_norm,smaller_score_norm,smaller_margin,clean_winner_moved,smaller_score_no_margin_shrink,clean_tie,both_norms_smaller,fixed_pair',
      ([name,len(b),*b[:,1:].sum(0)] for name,b in [('all',a),('recovered',a[a[:,0]==1])]))

table('witness','board,eligible_index,relative_tick,recovered,gap0,gap_t,erosion0,erosion_t,norm0,norm_t',witness)
