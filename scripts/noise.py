"""Exact pairwise merging attack, and the matching scalar sign memory."""
from fractions import Fraction as F
import csv
from pathlib import Path

def simulate(rho,n,b):
    # Initial separation D = 1. Admissible errors have norm <= 2^(-b-1).
    rad=F(1,2**(b+1))
    x,y=F(-1,2),F(1,2)
    for _ in range(n):
        x*=rho
        y*=rho
        step=min(rad,(y-x)/2)
        x+=step
        y-=step
    return y-x

def bound(rho,n):
    S=sum(rho**i for i in range(n))
    b=0
    while 2**b * rho**n <= S:b+=1
    assert simulate(rho,n,b)==rho**n-S/2**b>0
    if b:assert simulate(rho,n,b-1)==0
    return b
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    with (Path(__file__).resolve().parents[1]/'mars/suffix.csv').open() as f:
        n=max(int(r['shared_moves']) for r in csv.DictReader(f))
    print('suffix length',n,'initial distance bound 1')
    print('rho final_only repeated')
    for rho in (F(1,2),F(3,4),F(9,10),F(19,20),F(99,100),F(1)):
        last=next(b for b in range(100) if 2**b*rho**n>1)
        print(str(rho),last,bound(rho,n))
    for n in range(1,101):
        for i in range(1,11):bound(F(i,10),n)
    print('1000 rational boundary checks passed')
