"""Experimental 4+2 priority groups. Keep the 3-bit file and final codes intact."""
from pathlib import Path
from contextlib import ExitStack
import json
import math
import shutil
import numpy as np
from . import sfcodec as c

FORMAT = 'sf-priority-v1'


def _tiles(m):
    if m['group']!=64:
        raise ValueError('Expected group 64')
    for p in m['parameters']:
        if len(p['shape'])!=2:
            continue
        rows,w=p['shape']
        width=p.get('storage_width',w)
        if rows<=0 or w<=0 or width!=w+(-w%64):
            raise ValueError('Unexpected dimensions')
        for i in range(0,rows,512):
            yield p['name'],i,min(512,rows-i)*width//64


def _split(nibbles):
    # Packed bytes hold successive nibbles ABCD EFGH. Split AB EF and CD GH.
    a=np.frombuffer(nibbles,'u1').reshape(-1,16,2)
    for v in (a>>2,a):
        yield ((v[:,:,0]&48)<<2 | (v[:,:,0]&3)<<4 |
               (v[:,:,1]&48)>>2 | (v[:,:,1]&3)).copy()


def _pairs(data):
    return ((data[:,:,None]>>np.array([6,4,2,0],dtype='u1'))&3).reshape(-1,64)


def schedule(origin,dest,mask):
    """Write a new dense receiver package. One bit of mask metadata per group."""
    origin,dest=Path(origin),Path(dest)
    m=c.verify(origin,8)
    if m['format'] not in ('sf-nested-v1','sf-padded-v1'):
        raise ValueError('Expected nested origin')
    if mask.dtype!=np.bool_ or mask.shape!=(sum(n for _,_,n in _tiles(m)),):
        raise ValueError('One boolean per group required')
    dest.mkdir(parents=True,exist_ok=False)
    for f in c.needed(m,3):
        shutil.copyfile(origin/f,dest/f)
    pos=0
    with ExitStack() as st:
        f4,f8=[st.enter_context((origin/c.FILES[b]).open('rb')) for b in (4,8)]
        start,end=[st.enter_context((dest/c.FILES[b]).open('wb')) for b in (4,8)]
        for _,i,n in _tiles(m):
            if i==0:
                start.write(c._exact(f4,64))
                start.write(c._exact(f8,1024))
            start.write(c._exact(f4,n*8))
            keep=mask[pos:pos+n]
            pos+=n
            start.write(np.packbits(keep).tobytes())
            mid,low=_split(c._exact(f8,32*n))
            start.write(mid[keep].tobytes())
            end.write(mid[~keep].tobytes())
            end.write(low.tobytes())
        if f4.read(1) or f8.read(1):
            raise ValueError('Trailing data')
    m['format']=FORMAT
    for b in (4,8):
        p=dest/c.FILES[b]
        m['files'][p.name]=dict(bytes=p.stat().st_size,sha256=c.digest(p))
    (dest/c.INDEX).write_text(json.dumps(m,separators=(',',':'),allow_nan=False))
    return c.sizes(dest)


def unpack(folder,bits,m):
    if bits not in (4,8) or m['group']!=64:
        raise ValueError('Invalid refinement')
    with ExitStack() as st:
        base,start=[st.enter_context((Path(folder)/c.FILES[b]).open('rb')) for b in (3,4)]
        end=st.enter_context((Path(folder)/c.FILES[8]).open('rb')) if bits==8 else None
        for p in m['parameters']:
            name,shape=p['name'],tuple(p['shape'])
            if len(shape)!=2:
                data=c._exact(base,4*math.prod(shape))
                yield name,shape,None,np.frombuffer(data,'<f4').reshape(shape).copy()
                continue
            rows,w=shape
            width=p.get('storage_width',w)
            if width!=w+(-w%64) or min(rows,w)<=0:
                raise ValueError('Invalid geometry')
            c._exact(base,32)
            four=np.frombuffer(c._exact(start,64),'<f4')
            eight=np.frombuffer(c._exact(start,1024),'<f4')
            six=eight.reshape(64,4).mean(1)
            for i in range(0,rows,512):
                n=min(512,rows-i)*width//64
                scale=np.frombuffer(c._exact(base,2*n),'<f2')
                ids=c.decode_codes([c._exact(base,24*n),c._exact(start,8*n)],64*n).reshape(n,64)
                flags=np.unpackbits(np.frombuffer(c._exact(start,(n+7)//8),'u1'))
                if flags[n:].any():raise ValueError('Nonzero mask padding')
                keep=flags[:n].astype(bool)
                k=int(keep.sum())
                mid=np.empty((n,16),'u1')
                mid[keep]=np.frombuffer(c._exact(start,k*16),'u1').reshape(k,16)
                if end is None:
                    y=four[ids]
                    y[keep]=six[(ids[keep]<<2)|_pairs(mid[keep])]
                else:
                    mid[~keep]=np.frombuffer(c._exact(end,(n-k)*16),'u1').reshape(-1,16)
                    low=np.frombuffer(c._exact(end,n*16),'u1').reshape(-1,16)
                    y=eight[(ids<<4)|(_pairs(mid)<<2)|_pairs(low)]
                y*=scale[:,None]
                yield name,shape,i,y.reshape(-1,width)[:,:w]
        if base.read(1) or start.read(1) or (end and end.read(1)):
            raise ValueError('Trailing data')


def benefits(origin,weights,energy):
    """Estimate reduction of squared error per equal-cost 16-byte group."""
    origin=Path(origin)
    m=c.verify(origin,8)
    if m['format']!='sf-nested-v1' or m['group']!=64:
        raise ValueError('Aligned g64 source required for ranking')
    with ExitStack() as st:
        b,f,l=[st.enter_context((origin/c.FILES[k]).open('rb')) for k in (3,4,8)]
        for p in m['parameters']:
            name=p['name']
            if len(p['shape'])!=2:
                c._exact(b,4*math.prod(p['shape']))
                continue
            rows,w=p['shape']
            if w%64:raise ValueError('Unaligned matrix')
            c._exact(b,32)
            four=np.frombuffer(c._exact(f,64),'<f4')
            six=np.frombuffer(c._exact(l,1024),'<f4').reshape(64,4).mean(1)
            imp=np.asarray(energy.get(name,np.ones(w)),dtype='f4')
            if imp.shape!=(w,) or not np.isfinite(imp).all() or (imp<0).any():
                raise ValueError('Invalid calibration')
            imp=imp/max(1.e-20,float(imp.mean()))
            for i in range(0,rows,512):
                n=min(rows-i,512)*w//64
                x=weights[name][i:i+512].reshape(n,64)
                sc=np.frombuffer(c._exact(b,2*n),'<f2')[:,None]
                ids=c.decode_codes([c._exact(b,24*n),c._exact(f,8*n)],64*n).reshape(n,64)
                mid=next(_split(c._exact(l,n*32)))
                diff=(x-four[ids]*sc)**2-(x-six[(ids<<2)|_pairs(mid)]*sc)**2
                yield name,diff.sum(1), (diff.reshape(-1,w)*imp).reshape(n,64).sum(1)
