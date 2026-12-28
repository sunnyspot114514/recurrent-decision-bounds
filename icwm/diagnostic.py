"""Retrospective decomposition. Reads true test states, never used for prediction."""
from sampling import fit,schedules,read,signal,phi,Path,sys,np
from sampling_score import rows

def run(root,folder):
    train=[]
    for i in range(64):
        s,x=read(root,i,'early')
        train.append((s,np.concatenate([x,read(root,i,'train')[1]])))
    cut=np.loadtxt(root/'eligibility.csv',delimiter=',')
    ok=cut[:,5]==cut[:,6]
    locked=np.load(folder/'sampling.npz')
    assert np.array_equal(locked['ids'],cut[ok,:4])
    table=[]
    for k,pairs in schedules():
        if k not in ('early','gap','far0'):continue
        for suffix,ws in fit(train,pairs):
            all_boards=[]
            for i in range(2404,3172):
                s,x=read(root,i,'early')
                t,z=read(root,i,'test')
                assert np.array_equal(s,t) and np.isfinite(z).all()
                assert np.array_equal(s,t)
                free=x[0];pred=[];local=[]
                for j,w in enumerate(ws):
                    local.append((phi(x[0] if j==0 else z[j-1],s,True)@w)[...,0])
                    free=phi(free,s,True)@w
                    pred.append(free[...,0])
                all_boards.append(np.stack([signal(z[...,0]),signal(np.array(local)),signal(np.array(pred))],axis=-1))
            true,reset,free=np.moveaxis(np.vstack(all_boards)[ok],-1,0)
            assert np.array_equal(np.where(free<0,np.arange(4,10),10).min(1),locked[k+suffix][:,0])
            e=reset-true
            d=free-reset
            for j in range(6):
                a,b=e[:,j],d[:,j]
                mse=np.mean((free[:,j]-true[:,j])**2)
                parts=[np.mean(a*a),np.mean(b*b),2*np.mean(a*b)]
                assert np.isclose(sum(parts),mse)
                table.append([k+suffix,j+4,len(a),mse,*parts])
    rows(folder/'diagnostic.csv','model,step,n,free_mse,reset_mse,propagation_mse,cross',table)

if __name__=='__main__': run(Path(sys.argv[1]),Path(sys.argv[2]))
