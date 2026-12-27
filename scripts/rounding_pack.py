"""Losslessly pack 9-significant-digit FP32 scores, with a shared order per run."""
from pathlib import Path
import numpy as np
import sys,itertools
src,out=map(Path,sys.argv[1:])
for key,count,size in [('raw',768,64),('masks',64,8)]:
    layout=None
    with (src/(key+'.csv')).open() as f:
        groups=itertools.groupby(f,key=lambda line:int(line.split(',',1)[0]))
        for begin in range(2404,2404+count,size):
            scores=[]
            legal=[]
            errors=[]
            for i in range(begin,begin+size):
                j,group=next(groups)
                assert j==i
                lines=list(group)
                mask=int(lines[0].split(',')[4])
                assert all(int(z.split(',',5)[4])==mask for z in lines)
                a=np.fromstring(','.join(z.strip() for z in lines),sep=',').reshape(len(lines),6+mask.bit_count())
                order=a[:,1:4].astype(np.int16)
                if layout is None: layout=order
                assert np.array_equal(layout,order)
                scores.append(a[:,6:].astype('f'))
                errors.append(a[:,5].astype('f'))
                legal.append(mask)
            np.savez_compressed(out/f'{key}_{begin}.npz',layout=layout,legal=np.array(legal,dtype='uint64'),
                                scores=np.hstack(scores),errors=np.array(errors))
        assert next(groups,None) is None
