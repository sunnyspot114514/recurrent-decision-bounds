"""Replay every move with a separate rule implementation and count response classes."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, sys
def cell(s):
    assert len(s)==2 and s[0] in 'abcdefgh' and s[1] in '12345678'
    return (ord(s[0])-97,int(s[1])-1)
def play(board,s):
    x,y=board
    p=cell(s)
    assert p not in x|y
    flips=set()
    for a in (-1,0,1):
        for b in (-1,0,1):
            i,j=p
            chain=set()
            i+=a
            j+=b
            while (i,j) in y:
                chain.add((i,j))
                i+=a
                j+=b
            if (i,j) in x:
                flips.update(chain)
    assert flips
    return y-flips,x|flips|{p}
def verify(path):
    with open(path,newline='') as f:
        reader=csv.reader(f)
        header=next(reader)
        q=header[1:-1]
        assert q[0]=='stop' and len(set(q))==len(q)
        data=list(reader)
    seen=set()
    rows=[]
    for prefix,*fields in data:
        assert len(prefix)==32 and len(fields)==len(q)+1 and float(fields[-1])>=0
        board=({(3,4),(4,3)},{(3,3),(4,4)})
        for j in range(0,32,2):
            board=play(board,prefix[j:j+2])
        key=tuple(map(frozenset,board))
        assert key not in seen
        seen.add(key)
        for query,answer in zip(q,fields):
            play(board if query=='stop' else play(board,query),answer)
        rows.append(tuple(fields[:-1]))
    print('prefixes',len(rows),'queries',q,'responses',len(rows)*len(q))
    for k in range(1,len(q)+1):
        count=Counter(r[:k] for r in rows)
        # Encode a response row by its index and decode every query.
        decoder=sorted(count)
        code={r:i for i,r in enumerate(decoder)}
        assert all(decoder[code[r[:k]]]==r[:k] for r in rows)
        bits=(len(count)-1).bit_length()
        print(q[:k],len(count),'classes',bits,'bits')
    group=defaultdict(set)
    for r in rows:group[r[0]].add(r[1:])
    n=max(map(len,group.values()))
    print('STOP supplied free',n,'classes in largest fiber',(n-1).bit_length(),'bits')
    print('10-bit whole-row failures',len(rows)-sum(sorted(count.values(),reverse=True)[:1024]))
    for margin in (0.0001,0.001,0.01):
        sub=[r for r,d in zip(rows,data) if float(d[-1])>=margin]
        print('gap >=',margin,len(sub),'rows',len(set(sub)),'classes')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Use Python without -O')
    verify(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'mars/policy.csv')
