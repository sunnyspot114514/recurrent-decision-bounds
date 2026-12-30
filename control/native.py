"""Unforced first crossing, separated from fixed-budget timing."""
from audit import *

p=np.load(dst/(tag+'.npz'))
pred=p['pred']
y=np.concatenate([labels(board(i))[0] for i in range(N,TOTAL)])
base=pred[:,0,2]
rows=[]
for j,name in enumerate(p['names']):
    t=pred[:,j,2]
    cert=pred[:,j,3].astype(bool)
    assert np.array_equal(base[cert],t[cert])
    rows.append([name,len(t),sum(base<=H),sum(t<=H),sum((t==base)&(base<=H)),
                 sum((t==y)&(y<=H)),sum((t==y)&(y==H+1)),
                 sum(cert&(base<=H)),sum(cert&(t==y)&(y<=H))])
table('native','method,count,full_calls,calls,agree_on_full_calls,exact_events,correct_none,certified_calls,certified_correct_events',rows)
