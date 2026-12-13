"""Bitloom Phase 2. Adaptive channel scaling + early fourth-bit planes."""
from pathlib import Path
from contextlib import ExitStack
import json,math
import numpy as np
from .sfcodec import FILES, STAGES, INDEX, LEVELS, digest, sizes, learn, encode_codes, decode_codes, _exact


def normalise(x,gain):
    z=x*gain
    mx=np.abs(z.reshape(-1,64)).max(1)
    return z,mx


def quant(z,mx,bounds):
    low,step=bounds
    scale_id=np.rint((np.log2(mx.clip(min=1e-30))-low)/step).clip(0,254).astype('u1')+1
    scale_id[mx==0]=0
    scales=recover(scale_id,bounds)
    y=z.reshape(-1,64)/np.where(scales>0,scales,1)[:,None]
    return scale_id,scales,y.clip(-1,1).ravel()


def recover(ids,bounds):
    low,step=bounds
    s=np.exp2(low+(ids.astype('f4')-1)*step)
    s[ids==0]=0
    return s


def indices(y,table):
    q=table[np.rint(np.abs(y)*LEVELS).astype('i4')]
    q |= np.signbit(y).astype('u1')<<7
    return q


def candidate(x,importance,fixed=None):
    # A separate row sample chooses the channel exponent using calibration statistics.
    stride=max(1,math.ceil(x.size/262144))
    s=x[::stride]
    imp=np.asarray(importance,dtype='f4')
    if imp.shape!=(x.shape[1],) or not np.isfinite(imp).all() or (imp<0).any():
        raise ValueError('Invalid activation statistics')
    imp=imp/max(float(imp.mean()),1e-20)
    best=None
    for a in ([fixed] if fixed is not None else [0.,.25,.5,.75] if np.ptp(imp)>1e-6 else [0.]):
        gain=(np.sqrt(imp.clip(min=1e-8))**a).clip(.125,8).astype('<f2').astype('f4')
        z,mx=normalise(s,gain)
        top=math.log2(max(float(mx.max()),1e-15))
        bounds=[top-10,10/254]
        _,scales,y=quant(z,mx,bounds)
        books,table=learn(y)
        q=indices(y,table)
        def err(b):
            rec=(books[b][q>>(8-b)].reshape(-1,64)*scales[:,None]).reshape(s.shape)/gain
            return float(np.mean((s-rec)**2*imp,dtype='f8'))/max(float(np.mean(s*s*imp,dtype='f8')),1e-25)
        e3,e4=err(3),err(4)
        if best is None or e3<best['e3']:
            best=dict(e3=e3,e4=e4,alpha=a,gain=gain,books=books,table=table)
    return best


def plan(weights,stats,asset_bytes,limit=640000000,share=.40,margin=100000):
    plans={}
    start=total=asset_bytes
    for i,(name,x) in enumerate(weights.items()):
        if x.ndim!=2:
            start+=x.size*4
            total+=x.size*4
            continue
        if x.shape[1]%64: raise ValueError("Width must be a multiple of 64")
        c=candidate(x,stats.get(name,np.ones(x.shape[1],dtype='f4')))
        c['extra']=x.size//8+64
        c['early']=False
        plans[name]=c
        common=2*x.shape[1]+x.size//64
        start+=common+32+3*x.size//8
        total+=common+32+64+1024+x.size
        if len(plans)%25==0: print('Calibrated',len(plans),'matrices',flush=True)
    remaining=min(limit,int(total*share))-start-margin
    if remaining<0: raise ValueError("Base cannot fit this budget")
    def priority(name):
        c=plans[name]
        return (c['e3']-c['e4'])*weights[name].size/c['extra']
    for name in sorted(plans,key=priority,reverse=True):
        c=plans[name]
        if priority(name)>0 and c['extra']<=remaining:
            c['early']=True
            remaining-=c['extra']
    return plans


def pack2(folder,weights,assets,info,stats,limit=640000000,share=.40,margin=100000,locked=None,masks=None):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    for k,d in assets.items(): (folder/k).write_bytes(d)
    if locked is None:
        plans=plan(weights,stats,sum(map(len,assets.values())),limit,share,margin)
    else:
        plans={}
        for name,x in weights.items():
            if x.ndim!=2:continue
            early,alpha=locked[name]
            c=candidate(x,stats.get(name,np.ones(x.shape[1])),fixed=alpha)
            c.update(early=early,extra=x.size//8+64)
            plans[name]=c
    records=[]
    with ExitStack() as st:
        out={b:st.enter_context((folder/f).open('wb')) for b,f in FILES.items()}
        for name,x in weights.items():
            rec={'name':name,'shape':list(x.shape)}
            records.append(rec)
            if x.ndim!=2:
                out[3].write(x.astype('<f4').tobytes())
                continue
            c=plans[name]
            gain=c['gain']
            # Find the true upper endpoint on the full tensor, not just sampled rows.
            top=max(float(np.abs(x[i:i+512]*gain).max()) for i in range(0,len(x),512))
            if not math.isfinite(top): raise FloatingPointError(name)
            bounds=[math.log2(max(top,1e-15))-10,10/254]
            rec.update(bounds=bounds,early=c['early'])
            mask=(masks or {}).get(name)
            if mask is not None:
                if mask.shape!=(len(x),) or mask.dtype!=np.bool_ or c['early']:
                    raise ValueError('Invalid row mask')
                rec['mask']=np.packbits(mask).tobytes().hex()
            fourth=3 if c['early'] or mask is not None else 4
            out[3].write(gain.astype('<f2').tobytes())
            for b in STAGES:
                out[fourth if b==4 else b].write(c['books'][b].tobytes())
            for i in range(0,len(x),512):
                ids,_,y=quant(*normalise(x[i:i+512],gain),bounds)
                q=indices(y,c['table'])
                parts=encode_codes(q)
                out[3].write(ids.tobytes())
                if mask is None:
                    for b,data in zip((3,fourth,8),parts):out[b].write(data)
                else:
                    keep=mask[i:i+512]
                    extra=np.frombuffer(parts[1],'u1').reshape(len(keep),-1)
                    out[3].write(parts[0])
                    out[3].write(extra[keep].tobytes())
                    out[4].write(extra[~keep].tobytes())
                    out[8].write(parts[2])
    files={f.name:{'bytes':f.stat().st_size,'sha256':digest(f)} for f in sorted(folder.iterdir())}
    m=dict(format='sf-row-v3' if masks else 'sf-adaptive-v2',group=64,info=info,parameters=records,files=files)
    (folder/INDEX).write_text(json.dumps(m,separators=(',',':'),allow_nan=False))
    counts=sizes(folder)
    if counts[3]>limit or counts[3]/counts[8]>share:
        raise ValueError(f'Actual payload out of budget: {counts}')
    audit={k:{field:c[field] for field in ('alpha','early','e3','e4','extra')} for k,c in plans.items()}
    return counts,audit


def unpack2(folder,bits,m):
    with ExitStack() as st:
        fs={b:st.enter_context((Path(folder)/f).open('rb')) for b,f in FILES.items() if b<=bits}
        for p in m['parameters']:
            name,shape=p['name'],tuple(p['shape'])
            if len(shape)!=2:
                yield name,shape,None,np.frombuffer(_exact(fs[3],math.prod(shape)*4),'<f4').reshape(shape).copy()
                continue
            rows,w=shape
            gain=np.frombuffer(_exact(fs[3],2*w),'<f2').astype('f4')
            if 'mask' in p:
                mask=np.unpackbits(np.frombuffer(bytes.fromhex(p['mask']),'u1'))[:rows].astype(bool)
                books={b:np.frombuffer(_exact(fs[3 if b<=4 else 8],4*(1<<b)),'<f4')
                       for b in STAGES if b<=max(4,bits)}
                for i in range(0,rows,512):
                    keep=mask[i:i+512]
                    n=len(keep)*w
                    scales=recover(np.frombuffer(_exact(fs[3],n//64),'u1'),p['bounds'])
                    high=_exact(fs[3],n*3//8)
                    plane=np.zeros((len(keep),w//8),'u1')
                    for b,select in [(3,keep),(4,~keep)]:
                        if b<=bits:
                            count=int(select.sum())*w//8
                            plane[select]=np.frombuffer(_exact(fs[b],count),'u1').reshape(-1,w//8)
                    parts=[high,plane.tobytes()]
                    if bits==8:parts.append(_exact(fs[8],n//2))
                    q=decode_codes(parts,n).reshape(-1,w)
                    z=books[max(4,bits)][q]
                    if bits==3:z[~keep]=books[3][q[~keep]>>1]
                    yield name,shape,i,(z.reshape(-1,64)*scales[:,None]).reshape(-1,w)/gain
                continue
            fourth=3 if p['early'] else 4
            streams=[3]+([fourth] if fourth<=bits else [])+([8] if bits==8 else [])
            for b,stream in zip(STAGES,streams):
                book=np.frombuffer(_exact(fs[stream],4*(1<<b)),'<f4')
            for i in range(0,rows,512):
                n=min(512,rows-i)*w
                scales=recover(np.frombuffer(_exact(fs[3],n//64),'u1'),p['bounds'])
                parts=[_exact(fs[s],n*b//8) for s,b in zip(streams,(3,1,4))]
                codes=decode_codes(parts,n)
                a=(book[codes].reshape(-1,64)*scales[:,None]).reshape(-1,w)/gain
                yield name,shape,i,a
        if any(f.read(1) for f in fs.values()):raise ValueError('Trailing data')
