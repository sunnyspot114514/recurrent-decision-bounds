"""Independent move legality, mask and common-suffix verification."""
from pathlib import Path
from check import play
import sys,csv

def legal(x,y):
    moves=[]
    for i in range(64):
        a,b=i%8,i//8
        if (a,b) in x|y:continue
        for dx in [-1,0,1]:
            for dy in [-1,0,1]:
                if dx==dy==0:continue
                r,c=a+dx,b+dy
                if (r,c) not in y:continue
                while (r,c) in y:r,c=r+dx,c+dy
                if (r,c) in x:moves.append(i)
    return sum(1<<m for m in set(moves))

def replay(h):
    board=({(3,4),(4,3)},{(3,3),(4,4)})
    for i in range(0,len(h),2):board=play(board,h[i:i+2])
    return board

if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    source=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'mars/suffix.csv'
    with source.open() as f:rows=list(csv.DictReader(f))
    assert rows
    for row in rows:
        a,b=row['prefix_a'],row['prefix_b']
        assert a[:2]!=b[:2] and a[2:]==b[2:] and len(a)==2*(int(row['shared_moves'])+1)
        x,y=replay(a),replay(b)
        assert x!=y and legal(*x)==legal(*y)==int(row['legal_mask'])
        assert row['winner_a']!=row['winner_b']
        for s in 'ab':
            play(x,row['winner_'+s])
            play(y,row['winner_'+s])
            assert float(row[s+'_advantage_'+s])>=float(row['gap_'+s])>=.01
    print('verified pairs',len(rows))
    r=max(rows,key=lambda d:int(d['shared_moves']))
    print('longest recorded suffix',r['shared_moves'],'moves')
    print('first moves',r['prefix_a'][:2],r['prefix_b'][:2])
    print('shared legal moves',int(r['legal_mask']).bit_count())
    print('winners',r['winner_a'],r['winner_b'])
    print('gaps',r['gap_a'],r['gap_b'])
    print('minimum logit sup distance',(float(r['a_advantage_a'])+float(r['b_advantage_b']))/2)
