"""Check strict counterexamples in the small exported MarsMV4 certificate."""
import csv
from pathlib import Path
from check import play
def square(i):
    return (i%8,i//8)
root=Path(__file__).resolve().parents[1]/'mars/precision/evidence'
def rows(n):
    with (root/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def board_mask(x):
    return sum(1<<(8*j+i) for i,j in x)
def sym(p,t):
    i,j=p
    if t&1:i=7-i
    if t&2:j=7-j
    return (j,i) if t&4 else (i,j)
if not __debug__:raise SystemExit('Use Python without -O')
boards={}
base={int(r['row']):r for r in rows('baseline')}
for r in rows('histories'):
    state=({(3,4),(4,3)},{(3,3),(4,4)})
    for move in r['history'].split():state=play(state,move)
    i=int(r['row'])
    assert tuple(map(board_mask,state))==(int(base[i]['my']),int(base[i]['opp']))
    boards[i]=state
def index(r):return tuple(int(r[k]) for k in ('a','b','row'))
data={index(r):r for r in rows('replay')}
witness=set()
covered=set()
for r in rows('certificate'):
    a,b,i=index(r)
    w=data[a,b,i]
    assert int(w['ref'])==int(base[i]['winner'])
    assert float(w['new_logit'])>float(w['ref_logit'])
    mv=int(w['move'])
    play(boards[i],chr(97+mv%8)+str(1+mv//8))
    assert (a,b) not in covered
    for t in range(8):
        if all({sym(p,t) for p in side}==side for side in boards[i]):
            assert sym(square(int(w['ref'])),t)!=square(mv)
    covered.add((a,b))
    witness.add(i)
assert covered=={(a,b) for a in range(38) for b in range(19) if a+2*b<38}
print('strict counterexamples',len(covered),'boards',sorted(witness))
