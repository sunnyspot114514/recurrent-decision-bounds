"""Exact rational check of a 2D memory surrounding a frozen policy."""
import csv, math
from fractions import Fraction as F
from collections import Counter
from itertools import product
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with (root/'mars/policy.csv').open() as f:
    rows = list(csv.DictReader(f))

def check(count,rho,eps):
    queries = ['stop','g4','g3','g5','g6'][:count]
    answers = [tuple(row[q] for q in queries) for row in rows]
    freq = Counter(answers)
    books = list(freq)
    ids = {v:i for i,v in enumerate(books)}
    m = math.isqrt(len(books)-1)+1
    p,a,n = F(1),F(0),0
    while rho*p > (m-1)*(rho*a+eps):
        p,a,n = rho*p,rho*a+eps,n+1
    # All reachable points lie between these corners, with monotone rounding.
    delta = a*(m-1)/(2*p)
    table = {i:[math.floor(i+s*delta+F(1,2)) for s in (-1,1)] for i in range(m)}
    for target in answers:
        i,j = divmod(ids[target],m)
        for u,v in product(table[i],table[j]):
            assert (u,v)==(i,j) and books[u*m+v]==target
    p,a = rho*p,rho*a+eps
    k = math.ceil(p/a)
    assert k*k < len(books)
    # Opposite constant errors in coordinate 2 merge neighboring codewords.
    step = eps*p/((m-1)*a)
    assert 0 < step <= eps
    x,y = F(-1), F(-1)+F(2,m-1)
    for _ in range(n+1):
        x,y = rho*x+step,rho*y-step
    assert x==y
    q = next(i for i in range(count) if books[0][i]!=books[1][i])
    return dict(queries=count,classes=len(books),m=m,rho=str(rho),eps=str(eps),
                last_pass=n,first_fail=n+1,capacity_next=k*k,
                min_histories_lost=len(rows)-sum(sorted(freq.values(),reverse=True)[:k*k]),
                prefix_A=rows[0]['prefix'],prefix_B=rows[answers.index(books[1])]['prefix'],
                differing_query=queries[q],A=books[0][q],B=books[1][q],error_per_step=str(step))

if __name__=='__main__':
    if not __debug__: raise SystemExit('Assertions required')
    results = [check(c,r,F(1,d)) for c,r,d in product(
        (1,2,3,4,5),(F(9,10),F(19,20),F(99,100),F(1)),(1024,4096))]
    out = root/'results/memory'
    out.mkdir(exist_ok=True,parents=True)
    with (out/'policy_memory.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
