"""BLM1 CPU receiver. No dense model weights retained for projections or embeddings."""
import ctypes, functools, os, subprocess, sys, tempfile, threading
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import sfcodec as c
from .progressive import _config

@functools.lru_cache(maxsize=1)
def kernel():
    src=Path(__file__).with_name('kernel.cpp')
    with tempfile.TemporaryDirectory() as tmp:
        so=Path(tmp)/'k.so'
        flags=[]
        if sys.platform=='linux' and os.getenv('BITLOOM_SCALAR')!='1' and Path('/proc/cpuinfo').exists():
            flags_list=[set(line.split()) for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('flags')]
            if flags_list and all('avx2' in f for f in flags_list):
                flags.append('-mavx2')
        subprocess.run(['c++',*flags,'-std=c++17','-O3','-fPIC','-shared',str(src),'-o',str(so)],check=True)
        fun=ctypes.CDLL(str(so)).decode
    fun.argtypes=[ctypes.c_int]*5+[ctypes.c_void_p]*8
    fun.restype=None
    return fun

class Matrix:
    def __init__(self,shape,reader):
        rows,w=self.shape=shape
        self.width=w=w+(-w%64)
        if w<=0 or w%64 or w>1048576 or rows<1:raise ValueError('Invalid matrix')
        self.bits=reader.bits
        self.mode=self.bits
        if reader.priority and self.bits>=4:
            self._priority(rows,w,reader)
            return
        for k,f in enumerate((3,4,6)):
            if f<=self.bits:
                self.lut=reader.take(f,1<<(8 if f==6 else f),'<f4')
        if self.bits==6:self.lut=self.lut.reshape(64,4).mean(1)
        self.tiles=[]
        for i in range(0,rows,512):
            n=min(rows-i,512)*w
            scales=reader.take(3,n//64,'<f2').astype('f4')
            data=[reader.take(t,n*b//8,'u1') if self.bits>=t else None for t,b in [(3,3),(4,1),(6,2),(8,2)]]
            self.tiles.append((n,scales,data))

    def _priority(self,rows,w,reader):
        # Mode 46 combines four- and six-bit groups in the same tile.
        reader.take(3,8,'<f4')
        four=reader.take(4,16,'<f4')
        eight=reader.take(4,256,'<f4').copy()
        six=eight.reshape(64,4).mean(1)
        self.mode=46 if self.bits==4 else self.bits
        self.lut={4:np.concatenate((four,six)),6:six,8:eight}[self.bits]
        self.tiles=[]
        for i in range(0,rows,512):
            n=min(rows-i,512)*w
            groups=n//64
            scales=reader.take(3,groups,'<f2').astype('f4')
            base=reader.take(3,n*3//8,'u1')
            extra=reader.take(4,n//8,'u1')
            flags=np.unpackbits(reader.take(4,(groups+7)//8,'u1'))
            if flags[groups:].any():raise ValueError('Nonzero mask padding')
            keep=flags[:groups].astype(bool)
            k=int(keep.sum())
            early=reader.take(4,k*16,'u1')
            if self.bits==4:
                data=[base,extra,early,flags]
            else:
                mid=np.empty((groups,16),dtype='u1')
                mid[keep]=early.reshape(k,16)
                mid[~keep]=reader.take(6,(groups-k)*16,'u1').reshape(-1,16)
                low=reader.take(8,groups*16,'u1') if self.bits==8 else None
                data=[base,extra,mid,low]
            self.tiles.append((n,scales,data))

    def decode(self,index,start=0,rows=None,x=None,out=None):
        n,scales,data=self.tiles[index];w=self.width
        rows=rows if rows is not None else n//w
        if start<0 or rows<1 or (start+rows)*w>n:raise IndexError('row')
        if x is not None and w != self.shape[1]:
            if x.numel()!=self.shape[1]:raise ValueError("width")
            x=torch.nn.functional.pad(x.reshape(-1),(0,w-self.shape[1]))
        if x is not None and (x.numel()!=w or x.device.type!='cpu' or x.dtype!=torch.float32 or not x.is_contiguous()):raise ValueError('input')
        if out is None:out=torch.empty((rows,w) if x is None else (rows,),dtype=torch.float32,device='cpu')
        if out.dtype!=torch.float32 or not out.is_contiguous() or out.device.type!='cpu' or out.numel()!=rows*(w if x is None else 1):raise ValueError('output')
        kernel()(self.mode,n,w,start,rows,*[v.ctypes.data if v is not None else None for v in data],
                 self.lut.ctypes.data,scales.ctypes.data,x.data_ptr() if x is not None else None,out.data_ptr())
        return out[:,:self.shape[1]] if x is None else out

class Reader:
    def __init__(self,path,bits):
        if bits not in (3,4,6,8):raise ValueError('Invalid precision')
        self.priority=c.read_index(path)['format']=='sf-priority-v1'
        self.bits=bits;self.arr={};self.pos={}
        for k,name in [(3,'base.sf3'),(4,'plus1.sf4'),(6,'mid.blm'),(8,'low.blm')]:
            if k<=bits:
                self.arr[k]=np.memmap(path/name,mode='r',dtype='u1') if (path/name).stat().st_size else np.empty(0,'u1')
                self.pos[k]=0
    def take(self,k,n,dt):
        s=self.pos[k];end=s+n*np.dtype(dt).itemsize
        if end>len(self.arr[k]):raise ValueError('Truncated plane')
        self.pos[k]=end
        return self.arr[k][s:end].view(dt)
    def finish(self):
        if any(len(v)!=self.pos[k] for k,v in self.arr.items()):raise ValueError('Unexpected suffix')

class Embedding(nn.Module):
    def __init__(self,m):
        super().__init__();self.m=m
    def forward(self,ids):
        ix=ids.flatten().tolist()
        if any(i<0 or i>=self.m.shape[0] for i in ix):raise IndexError('token')
        return torch.cat([self.m.decode(i//512,i%512,1) for i in ix]).reshape(*ids.shape,-1)

class Linear(nn.Module):
    def __init__(self,m,bias):
        super().__init__();self.m=m;self.bias=bias
        self.out_features,self.in_features=m.shape
    def forward(self,x):
        x=x.float().contiguous()
        y=x.new_empty((*x.shape[:-1],self.out_features))
        one=x.numel()==self.in_features
        for i in range(len(self.m.tiles)):
            tile=y[...,512*i:512*(i+1)]
            if one:self.m.decode(i,x=x,out=tile)
            else:
                # Match the dense addmm path for biased prompt projections.
                bias=None if self.bias is None else self.bias[512*i:512*(i+1)]
                tile.copy_(torch.nn.functional.linear(x,self.m.decode(i),bias))
        if one and self.bias is not None:y+=self.bias
        return y

def load(path,bits):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import no_init_weights
    cfg=_config(path)
    with no_init_weights():
        net=AutoModelForCausalLM.from_config(cfg,dtype=torch.float32,trust_remote_code=False)
    net.tie_weights()
    meta=c.read_index(path)
    if meta['format'] not in ('sf-nested-v1','sf-padded-v1','sf-priority-v1') or meta['group']!=64:raise ValueError('Only nested g64')
    rd=Reader(path,bits)
    params=dict(net.named_parameters())
    aliases={}
    for name,p in net.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(p),[]).append(name)
    for r in meta['parameters']:
        name=r['name'];p=params.pop(name)
        if list(p.shape)!=r['shape']:raise ValueError(name)
        if p.ndim!=2:
            p.data.copy_(torch.from_numpy(rd.take(3,p.numel(),'<f4').copy()).view_as(p))
            continue
        m=Matrix(tuple(p.shape),rd)
        for alias in aliases[id(p)]:
            mod,attr=alias.rsplit('.',1)
            layer=net.get_submodule(mod)
            parent,_,key=mod.rpartition('.')
            if attr!='weight':raise ValueError(alias)
            if isinstance(layer,nn.Linear):replacement=Linear(m,layer.bias)
            elif isinstance(layer,nn.Embedding):replacement=Embedding(m)
            else:raise ValueError('Unknown module '+mod)
            setattr(net.get_submodule(parent),key,replacement)
    if params:raise ValueError('Missing weights')
    rd.finish()
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    tok.chat_template=meta['info'].get('chat')
    return net.eval().requires_grad_(False),tok,meta['info'].get('eos')
