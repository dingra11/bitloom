"""Versioned content-addressed delivery on plain HTTP servers or local disk."""
import contextlib, hashlib, json, os, re, shutil, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener
from threading import Lock
from http.client import HTTPException
from . import sfcodec as c

HASH = re.compile('[0-9a-f]{64}')
TIERS = (3,4,6,8)
def sha(b): return hashlib.sha256(b).hexdigest()

def atomic(path, data):
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        f.write(data)
    os.replace(f.name,path)

def check(pin):
    if not HASH.fullmatch(pin): raise ValueError('Expected lowercase SHA-256')
    return pin

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None


class BudgetExceeded(ValueError):
    pass


class Ledger:
    """Limit application body bytes across all workers and retries."""
    def __init__(self, limit, spent=0):
        if limit is not None and (type(limit)!=int or limit<spent):
            raise BudgetExceeded("Payload budget exceeded")
        self.limit=limit
        self.spent=spent
        self.lock=Lock()

    def reserve(self,n):
        with self.lock:
            if self.limit is not None and self.spent+n>self.limit:
                raise BudgetExceeded("Payload budget exceeded")
            self.spent+=n

    def refund(self,n):
        with self.lock:
            self.spent-=n


def read(url, offset=0):
    u=urlsplit(str(url))
    if not u.scheme:
        f=Path(url).open('rb')
        f.seek(offset)
        return f
    if not (u.scheme=='https' or u.scheme=='http' and u.hostname in ('localhost','127.0.0.1')):
        raise ValueError('Use HTTPS, loopback or a local directory')
    headers={'Range':f'bytes={offset}-'} if offset else {}
    return build_opener(NoRedirect()).open(Request(str(url),headers=headers),timeout=60)

def publish(origin, registry, name, chunk=4<<20):
    """Index a prepared uniform or priority package. Split the last four bits into two planes."""
    if not re.fullmatch('[A-Za-z0-9_-][A-Za-z0-9._-]*',name): raise ValueError('Invalid name')
    if not 1024<=chunk<=16<<20: raise ValueError('Invalid chunk')
    src=Path(origin); reg=Path(registry); m=c.verify(src,8)
    if m['format'] not in ('sf-nested-v1','sf-padded-v1','sf-priority-v1') or m['group']!=64: raise ValueError('Expected nested g64')
    from .planes import split,split_priority
    files={}
    with tempfile.TemporaryDirectory() as tmp:
        (split_priority if m['format']=='sf-priority-v1' else split)(src,m,Path(tmp))
        for p in sorted(list(src.iterdir())+list(Path(tmp).iterdir())):
            if p.name not in set(m['files'])|{c.INDEX,'mid.blm','low.blm'} or p.name==c.FILES[8]:continue
            parts=[]
            with p.open('rb') as f:
                while data:=f.read(chunk):
                    h=sha(data); dest=reg/'blobs'/h
                    if not dest.exists() or c.digest(dest)!=h:atomic(dest,data)
                    parts.append([h,len(data)])
            tier={c.FILES[4]:4,'mid.blm':6,'low.blm':8}.get(p.name,3)
            files[p.name]=dict(tier=tier,parts=parts,sha256=c.digest(p))
    manifest=dict(format='blm1',files=files)
    data=json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()
    pin=sha(data)
    atomic(reg/'versions'/pin,data)
    index=reg/'registry.json'
    names=json.loads(index.read_bytes()) if index.exists() else {}
    names[name]=pin
    atomic(index,json.dumps(names,sort_keys=True).encode())
    return pin

def _unique_fields(items):
    out={}
    for k,v in items:
        if k in out:raise ValueError('Duplicate index field')
        out[k]=v
    return out


class Store:
    def __init__(self,url,pin,cache,offline=False,workers=4,budget=None):
        self.url=str(url).rstrip('/')
        self.pin=check(pin);self.root=Path(cache);self.offline=offline
        self.folder=self.root/'versions'/pin
        self.workers=max(1,min(12,workers))
        idx=self.folder/'index.blm'
        self.meta_bytes=0
        self.ledger=Ledger(budget)
        if not idx.exists() or c.digest(idx)!=pin:
            if offline:raise FileNotFoundError(idx)
            if budget==0:raise BudgetExceeded("Manifest budget exceeded")
            with read(self.url+'/versions/'+pin) as f:
                cap=16<<20
                if budget is not None:cap=min(budget,cap)
                if hasattr(f,'headers') and int(f.headers.get('Content-Length',0))>cap:
                    raise BudgetExceeded("Manifest budget exceeded")
                data=f.read(cap)
                self.ledger.reserve(len(data))
            if sha(data)!=pin:raise ValueError('Manifest mismatch')
            atomic(idx,data);self.meta_bytes=len(data)
        with idx.open('rb') as f:
            raw=f.read((16<<20)+1)
        if len(raw)>16<<20 or sha(raw)!=pin:raise ValueError('Invalid local index')
        meta=json.loads(raw,object_pairs_hook=_unique_fields)
        if not isinstance(meta,dict) or set(meta)!={'format','files'} or not isinstance(meta['files'],dict):
            raise ValueError('Invalid index fields')
        self.files=meta['files']
        allowed=set(c.ASSETS)|{c.INDEX,c.FILES[3],c.FILES[4],'mid.blm','low.blm'}
        if meta['format']!='blm1' or not self.files.keys()<=allowed:raise ValueError('Unsupported package')
        tiers={c.FILES[4]:4,'mid.blm':6,'low.blm':8}
        required=set(tiers)|{c.INDEX,c.FILES[3]}
        if not required<=self.files.keys():raise ValueError('Missing planes')
        lengths={}
        for name,entry in self.files.items():
            if (not isinstance(entry,dict) or set(entry)!={'tier','sha256','parts'}
                or type(entry['tier'])!=int or not isinstance(entry['parts'],list)
                or not isinstance(entry['sha256'],str)):
                raise ValueError('Malformed file entry')
            if entry['tier']!=tiers.get(name,3):raise ValueError('Invalid tier')
            check(entry['sha256'])
            for part in entry['parts']:
                if not isinstance(part,list) or len(part)!=2 or not isinstance(part[0],str):
                    raise ValueError('Malformed chunk')
                h,n=part
                check(h)
                if lengths.setdefault(h,n)!=n:raise ValueError('Inconsistent length')
                if type(n)!=int or not 0<n<=16<<20:raise ValueError('Bad chunk length')
        self._ok={}

    def parts(self,bits):
        if bits not in TIERS:raise ValueError('Choose 3,4,6,8')
        return {h:n for e in self.files.values() if e['tier']<=bits for h,n in e['parts']}

    def valid(self,h):
        p=self.root/'blobs'/h
        if not p.exists():return False
        st=p.stat()
        stamp=(st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns)
        if self._ok.get(h)==stamp:return True
        if c.digest(p)!=h:return False
        self._ok[h]=stamp
        return True

    def estimate(self,bits):
        return self.meta_bytes+sum(n for h,n in self.parts(bits).items() if not self.valid(h))

    def _resumable_body_floor(self, parts):
        """Optimistic transfer floor. The ledger still enforces actual body bytes."""
        total = self.meta_bytes
        for digest, length in parts.items():
            if self.valid(digest):
                continue
            partial = self.root/'blobs'/(digest+'.part')
            if self.offline or not partial.is_file():
                total += length
                continue
            offset = partial.stat().st_size
            if offset < length:
                total += length-offset
            elif offset != length or c.digest(partial) != digest:
                total += length
        return total

    def _get(self,item):
        h,n=item
        p=self.root/'blobs'/h
        if self.valid(h):return 0
        if self.offline:raise FileNotFoundError(h)
        part=p.with_suffix('.part')
        received=0
        for attempt in range(3):
            try:
                offset=part.stat().st_size if part.exists() else 0
                if offset==n and c.digest(part)==h:
                    os.replace(part,p)
                    return received
                if offset>=n:part.unlink();offset=0
                with read(self.url+'/blobs/'+h,offset) as f:
                    if getattr(f,'status',None)==200:offset=0
                    if hasattr(f,'headers'):
                        if f.status not in (200,206):raise ValueError("HTTP response")
                        if f.status==206 and f.headers.get('Content-Range')!=f'bytes {offset}-{n-1}/{n}':
                            raise ValueError('Incorrect range')
                        if int(f.headers.get('Content-Length',n-offset))!=n-offset:
                            raise ValueError('Incorrect length')
                    elif os.fstat(f.fileno()).st_size!=n:
                        raise ValueError('Incorrect file size')
                    self.ledger.reserve(n-offset)
                    left=n-offset
                    try:
                        with part.open('ab' if offset else 'wb') as g:
                            while left:
                                data=f.read(min(65536,left))
                                if not data:break
                                left-=len(data)
                                received+=len(data)
                                g.write(data)
                    finally:
                        self.ledger.refund(left)
                if part.stat().st_size!=n:raise EOFError(h)
                if c.digest(part)!=h:
                    part.unlink()
                    raise ValueError('Corrupt transfer')
                os.replace(part,p)
                return received
            except BudgetExceeded:raise
            except (HTTPException,OSError,EOFError,ValueError):
                if attempt==2:raise
                time.sleep(.15*(2**attempt))

    def pull(self,bits,budget=None):
        import fcntl
        self.root.mkdir(exist_ok=True,parents=True)
        with (self.root/'lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            self._ok.clear()
            parts=self.parts(bits)
            self.ledger=Ledger(budget,self.meta_bytes)
            need=self.estimate(bits)
            if budget is not None and need>budget and self._resumable_body_floor(parts)>budget:
                raise BudgetExceeded('Payload budget exceeded')
            pending=[e for name,e in self.files.items() if e['tier']<=bits and
                     (not (self.folder/name).exists() or c.digest(self.folder/name)!=e['sha256'])]
            assembly=sum(n for e in pending for _,n in e['parts'])
            if shutil.disk_usage(self.root).free<need+assembly:raise OSError('Insufficient space')
            (self.root/'blobs').mkdir(exist_ok=True)
            with ThreadPoolExecutor(self.workers) as pool:
                delta=sum(pool.map(self._get,parts.items()))+self.meta_bytes
            self.meta_bytes=0
            for name,e in self.files.items():
                if e['tier']>bits:continue
                p=self.folder/name
                if e not in pending:continue
                tmp=None
                try:
                    with tempfile.NamedTemporaryFile(dir=self.folder,delete=False) as f:
                        tmp=Path(f.name)
                        for h,_ in e['parts']:
                            with (self.root/'blobs'/h).open('rb') as src:shutil.copyfileobj(src,f)
                    if c.digest(tmp)!=e['sha256']:raise ValueError('Bad assembly')
                    os.replace(tmp,p)
                finally:
                    if tmp is not None:tmp.unlink(missing_ok=True)
            atomic(self.folder/f'ready-{bits}',self.pin.encode())
            return dict(bits=bits,delta_bytes=delta,unique_bytes=sum(parts.values()),chunks=len(parts))
