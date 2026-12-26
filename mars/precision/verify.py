"""Recheck histories, symmetry, allocation coverage and margin certificates. Python 3.10+."""
import csv,itertools,sys
from pathlib import Path
from collections import defaultdict
p=Path(sys.argv[1])
def read(n):
    with (p/(n+'.csv')).open() as f:yield from csv.DictReader(f)
def put(n,rows):
    with (p/(n+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def move(x,y,k):
    if k in x or k in y:return set()
    r,c=divmod(k,8);out=set()
    for dr,dc in itertools.product(range(-1,2),repeat=2):
        if dr==dc==0:continue
        a,b=r+dr,c+dc;chain=set()
        while 0<=a<8 and 0<=b<8 and 8*a+b in y:
            chain.add(8*a+b);a+=dr;b+=dc
        if 0<=a<8 and 0<=b<8 and 8*a+b in x:out.update(chain)
    return out
def mask(x):return sum(1<<j for j in x)
def transform(i,t):
    r,c=divmod(i,8)
    if t&1:c=7-c
    if t&2:r=7-r
    return 8*c+r if t&4 else 8*r+c
def rots(x):return [mask(transform(i,t) for i in range(64) if x>>i&1) for t in range(8)]
base=list(read('baseline'))
assert len(base)==6466
z=defaultdict(dict)
for r in read('legal_logits'):z[int(r['row'])][int(r['square'])]=float(r['logit'])
seen=set();orbits=[];margins=[]
for i,r in enumerate(base):
    x,y,L,w=[int(r[k]) for k in ('my','opp','legal','winner')]
    pairs=list(zip(rots(x),rots(y)))
    if i>=2370:assert min(pairs) not in seen
    seen.add(min(pairs))
    assert int(r['row'])==i and mask(z[i])==L and min(z[i],key=lambda k:(-z[i][k],k))==w
    orb={transform(w,t) for t,v in enumerate(pairs) if v==(x,y)}
    orbits.append(orb)
    def gap(S):return min((z[i][w]-v for j,v in z[i].items() if j not in S),default=1e100)
    assert gap({w})==float(r['gap'])
    margins.append((gap({w}),gap(orb)))
for i,r in enumerate(read('histories'),2370):
    x,y={28,35},{27,36}
    for u in r['history'].split():
        if u=='--':
            assert not any(move(x,y,j) for j in range(64)) and any(move(y,x,j) for j in range(64))
            x,y=y,x
        else:
            k=(int(u[1])-1)*8+ord(u[0])-97
            flips=move(x,y,k);assert flips
            x,y=y-flips,x|flips|{k}
    d=base[i]
    assert i==int(r['row']) and (mask(x),mask(y))==(int(d['my']),int(d['opp']))
    assert {j for j in range(64) if move(x,y,j)}==set(z[i])
assert i==6465
print('4096 histories and legal masks verified')
def pairs(c):return {(n-2*j,j) for n in range(c+1) for j in range(n//2+1)}
cover=defaultdict(set);witnesses=set()
for r in read('replay'):
    a,b,i,t,j=map(int,[r[k] for k in ('a','b','row','ref','move')])
    assert int(base[i]['winner'])==t and i>=2370 and j in z[i]
    diff=float(r['new_logit'])-float(r['ref_logit'])
    assert diff>=0 and (diff>0 or j<=t)
    witnesses.add(i)
    if j not in orbits[i]:cover[i].add((a,b))
for n in range(1,len(witnesses)+1):
    sol=[s for s in itertools.combinations(sorted(witnesses),n) if set.union(*(cover[i] for i in s))>=pairs(37)]
    if sol:break
assert sol and len(pairs(37))==380
print('Exclusion set',sol[0])
remaining=pairs(37);cert=[]
for i in sol[0]:
    bad=remaining&cover[i]
    print(i,len(bad),margins[i],orbits[i])
    for a,b in sorted(bad):cert.append(dict(a=a,b=b,row=i))
    remaining-=bad
assert not remaining
put('certificate',cert)
summary=[]
for (a,b),it in itertools.groupby(read('scan'),key=lambda r:(int(r['a']),int(r['b']))):
    rr=list(it);assert len(rr)==6466
    for label,start,end in [('public',0,2370),('fresh',2370,6466),('all',0,6466)]:
        changed=equiv=simple=span=0
        for i in range(start,end):
            r=rr[i];assert i==int(r['row'])
            t=int(base[i]['winner']);m=int(r['move'])
            err=float(r['max_abs_error']);width=float(r['error_range']);g=margins[i][0]
            stable=m==t;h=float(r['min_gap_after'])
            assert stable==(h>0 or (h==0 and int(r['challenger'])>t))
            assert width<=2*err+1.e-12 and (stable or width>=g)
            changed+=int(not stable);equiv+=int(m not in orbits[i]);simple+=int(2*err<g);span+=int(width<g)
        summary.append(dict(a=a,b=b,dataset=label,n=end-start,flips=changed,orbit_flips=equiv,cert_inf=simple,cert_range=span))
        if (a,b)==(14,12):assert changed==0
put('summary',summary)
print('min gap, minimum f with box radius 2^(-f-1), tie-aware')
for ds,first,last in [('public',0,2370),('fresh',2370,6466),('all',0,6466)]:
 for rule in [0,1]:
    def test(f):
        eps=2.**(-f)
        for i in range(first,last):
            t=int(base[i]['winner']);S=orbits[i] if rule else {t}
            win=min(k for k in S if z[i][k]==z[i][t])
            for j in z[i].keys()-S:
                gap=z[i][t]-z[i][j]
                if gap<eps or (gap==eps and j<win):return False
        return True
    f=next(f for f in range(40) if test(f))
    print(ds,rule,min((margins[i][rule],i) for i in range(first,last)),f)
groups=defaultdict(list)
for r in read('bounds'):groups[r['set'],r['rule']].append(r)
assert len(groups)==6
for group,rr in groups.items():
    good=[(int(r['a']),int(r['b'])) for r in rr if r['witness']=='-1']
    cost=min(a+2*b for a,b in good)
    assert {(int(r['a']),int(r['b'])) for r in rr}==pairs(cost) and len(rr)==len(pairs(cost))
    for r in rr:
        j=int(r['witness']);s=int(r['alt'])
        if j==-1:assert int(r['checked'])==dict(public=2370,fresh=4096,all=6466)[group[0]]
        else:
            w=int(r['ref'])
            assert w==int(base[j]['winner']) and s in z[j] and s!=w
            if group[1]=='orbit':assert s not in orbits[j]
            assert float(r['alt_advantage'])>0 or (float(r['alt_advantage'])==0 and s<w)
    print(group,cost,good)
