"""Single-time paired-state forecasts on independently sampled boards."""
from timing_fit import labels,Path,sys,np,LogisticRegression,StandardScaler
root=Path(sys.argv[1])
e=np.loadtxt(root/'early.csv',delimiter=',')
assert e.shape==(1636*12,303) and np.isfinite(e).all() and (e[:,4]==3).all()
tr=e[:,0]<1124
ok=e[:,5]==e[:,6]
y=labels(root/'train.csv',e[tr])[ok[tr]]
test=~tr&ok
conditions=np.eye(6)[(2*e[:,1]+(e[:,2]==1)).astype(int)]
def prior(z):
    return (np.bincount(z-4,minlength=7)+1)/(len(z)+7)
probs=[np.tile(prior(y),(test.sum(),1))]
table=np.array([prior(y[mask.astype(bool)]) for mask in conditions[tr&ok].T])
probs.append(conditions[test]@table)
read=np.column_stack((np.log(np.maximum(e[:,7:10],1e-5)),e[:,10:12],e[:,8]-e[:,7]))
# Snapshot does not receive radius, axis identity, sign, velocity or earlier gains.
state=e[:,12:]
for X,c,add in [(read,.04,True),(state,.0002,False),(np.column_stack((read,state)),.0002,True)]:
    X=StandardScaler().fit(X[tr&ok]).transform(X)
    if add:X=np.column_stack((conditions*5,X))
    m=LogisticRegression(C=c,max_iter=1000).fit(X[tr&ok],y)
    assert np.array_equal(m.classes_,np.arange(4,11))
    probs.append(m.predict_proba(X[test]))
names=['prior','condition','readout','snapshot','combined']
header='board,axis,radius,sign,'+','.join(f'{name}_{t}' for name in names for t in range(4,11))
np.savetxt(root/'predictions.csv',np.column_stack([e[test,:4],*probs]),fmt='%.10g',delimiter=',',header=header,comments='')
np.savetxt(root/'eligibility.csv',e[~tr,:7],fmt='%.10g',delimiter=',')
