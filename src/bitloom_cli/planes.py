from pathlib import Path
import numpy as np
from . import sfcodec as c

def split(src,m,tmp):
    with (src/c.FILES[8]).open('rb') as f,(tmp/'mid.blm').open('wb') as mid,(tmp/'low.blm').open('wb') as low:
        for r in m['parameters']:
            if len(r['shape'])!=2:continue
            rows,w=r['shape'];w=r.get('storage_width',w)
            mid.write(c._exact(f,1024))
            for i in range(0,rows,512):
                n=min(rows-i,512)*w
                b=np.frombuffer(c._exact(f,n//2),'u1').reshape(-1,2)
                for v,d in ((b>>2,mid),(b,low)):
                    v=v&51
                    d.write(((v[:,0]&48)<<2 | (v[:,0]&3)<<4 | (v[:,1]&48)>>2 | (v[:,1]&3)).tobytes())
        if f.read(1):raise ValueError('Trailing bytes')


def split_priority(src,m,tmp):
    """Separate the remaining middle pairs from final pairs in a scheduled origin."""
    from .priority import _tiles
    with (src/c.FILES[4]).open('rb') as start,(src/c.FILES[8]).open('rb') as f, \
         (tmp/'mid.blm').open('wb') as mid,(tmp/'low.blm').open('wb') as low:
        for name,i,n in _tiles(m):
            if not i:c._exact(start,64+1024)
            c._exact(start,n*8)
            flags=np.unpackbits(np.frombuffer(c._exact(start,(n+7)//8),'u1'))
            if flags[n:].any():raise ValueError('Invalid group flags')
            early=int(flags.sum())
            c._exact(start,early*16)
            mid.write(c._exact(f,(n-early)*16))
            low.write(c._exact(f,n*16))
        if f.read(1) or start.read(1):raise ValueError('Trailing refinement')
