"""Pinned single-file GGUF transfers. All byte limits count response bodies."""
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
from .delivery import BudgetExceeded, Ledger, _unique_fields, atomic, check, read, sha
from .sfcodec import digest
from .ggstage import LIMIT, LAYOUT, decode, sizes, split


def parse(raw, pin):
    if len(raw)>LIMIT or sha(raw)!=check(pin):
        raise ValueError('Manifest digest mismatch')
    doc=json.loads(raw,object_pairs_hook=_unique_fields)
    if (not isinstance(doc,dict) or set(doc)!={'format','chunks','preview','exact'}
            or doc['format']!='bl-gguf-1' or not isinstance(doc['chunks'],list)
            or not doc['chunks']):
        raise ValueError('Bad GGUF manifest')
    def validate(h):
        if not isinstance(h,str):
            raise ValueError('Bad digest')
        check(h)
    validate(doc['preview'])
    validate(doc['exact'])
    lengths={}
    for row in doc['chunks']:
        if not isinstance(row,list) or len(row)!=6:
            raise ValueError('Bad chunk')
        kind,n,bp,dp,ep,fp=row
        if type(n)!=int or kind not in ('raw',*LAYOUT):
            raise ValueError('Bad chunk layout')
        b,d=sizes(kind,n)
        for h,size in ((bp,b),(dp,d),(ep,n),(fp,n)):
            if size:
                validate(h)
                if lengths.setdefault(h,size)!=size:
                    raise ValueError('Conflicting lengths')
            elif h is not None:
                raise ValueError('Unexpected refinement')
        if not d and not bp==ep==fp:
            raise ValueError('Invalid raw chunk')
    if not any(row[3] for row in doc['chunks']):
        raise ValueError('No progressive layers. Full download refused.')
    return doc


def local_meta(path,pin):
    with path.open('rb') as f:
        return parse(f.read(LIMIT+1),pin)


def manifest(reg,folder,pin,ledger):
    path=folder/(check(pin)+'.json')
    if path.exists():
        return local_meta(path,pin)
    cap=LIMIT if ledger.limit is None else min(LIMIT,ledger.limit)
    if cap==0:
        raise BudgetExceeded('No budget for manifest')
    with read(str(reg).rstrip('/')+'/'+pin) as f:
        if getattr(f,'status',200)!=200:
            raise ValueError('Unexpected manifest response')
        if int(getattr(f,'headers',{}).get('Content-Length',0))>cap:
            raise BudgetExceeded('Manifest exceeds limit')
        raw=f.read(cap)
        ledger.reserve(len(raw))
    doc=parse(raw,pin)
    atomic(path,raw)
    return doc


def blob(reg,folder,h,n,ledger):
    """Resume a partial response only at a confirmed byte boundary."""
    part=folder/(h+'.incoming')
    if part.is_symlink():
        raise ValueError('Refusing symlinked transfer')
    offset=part.stat().st_size if part.exists() else 0
    if offset>n:
        raise ValueError('Oversized incoming data')
    if offset<n:
        if ledger.limit is not None and ledger.spent+n-offset>ledger.limit:
            raise BudgetExceeded('Insufficient budget for the next chunk')
        with read(str(reg).rstrip('/')+'/'+h,offset) as stream:
            status=getattr(stream,'status',None)
            headers=getattr(stream,'headers',{})
            if status is None and os.fstat(stream.fileno()).st_size!=n:
                raise ValueError('Invalid local blob length')
            if status==200:
                if offset:
                    raise ValueError('Registry ignored Range. Full retry refused.')
            elif status is not None and (status!=206 or
                    headers.get('Content-Range')!=f'bytes {offset}-{n-1}/{n}'):
                raise ValueError('Bad byte range')
            remaining=n-offset
            if int(headers.get('Content-Length',remaining))!=remaining:
                raise ValueError('Unexpected response length')
            ledger.reserve(remaining)
            with part.open('ab' if offset else 'wb') as f:
                while remaining:
                    block=stream.read(min(65536,remaining))
                    if not block:
                        raise EOFError('Interrupted transfer. Repeat to resume.')
                    remaining-=len(block)
                    f.write(block)
    data=part.read_bytes()
    if len(data)!=n or sha(data)!=h:
        part.unlink()
        raise ValueError('Blob digest mismatch')
    return data,part


def previous(folder,pin,stage,stack):
    if pin is None:
        return None,{}
    doc=local_meta(folder/(check(pin)+'.json'),pin)
    path=folder/(doc[stage]+'.gguf')
    if digest(path)!=doc[stage]:
        raise ValueError('Earlier version is corrupt')
    stream=stack.enter_context(path.open('rb'))
    offsets={}
    pos=0
    for _,n,_,_,ep,fp in doc['chunks']:
        offsets[(fp if stage=='exact' else ep,n)]=pos
        pos+=n
    return stream,offsets


def transfer(reg,pin,folder,exact=False,report=lambda done,total:None,*,
             reuse_pin=None,max_bytes=None,plan=False):
    """Serialize writers in a cache, including writers using different manifests."""
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        guard=stack.enter_context((folder/'gguf.lock').open('a'))
        fcntl.flock(guard,fcntl.LOCK_EX)
        ledger=Ledger(max_bytes)
        doc=manifest(reg,folder,pin,ledger)
        stage='exact' if exact else 'preview'
        dest=folder/(doc[stage]+'.gguf')
        total=sum(c[1] for c in doc['chunks'])
        details=dict(stage=stage,model_bytes=total,manifest_fetched=ledger.spent,
                     profile='compact' if any(c[0]=='Q4_K' for c in doc['chunks']) else 'standard',
                     reused_revision_bytes=0,local_stage_bytes=0,
                     remaining_payload_upper_bound=0,extra_disk_upper_bound=0,
                     remaining_payload_bytes=0,unique_requests=0,resumed_bytes=0)
        if dest.exists():
            if digest(dest)!=doc[stage]:
                raise ValueError('Corrupt installed model')
            details['local_stage_bytes']=total
            return details if plan else (dest,ledger.spent)
        old,offsets=previous(folder,reuse_pin,stage,stack)
        preview=folder/(doc['preview']+'.gguf')
        original=folder/(doc['exact']+'.gguf')
        restored=None
        if not exact and original.is_file():
            if digest(original)!=doc['exact']:
                raise ValueError('Corrupt exact model')
            restored=stack.enter_context(original.open('rb'))
        if exact:
            if not preview.is_file() or digest(preview)!=doc['preview']:
                raise ValueError('Install verified preview first')
            lower=stack.enter_context(preview.open('rb'))
        part=dest.with_suffix('.partial')
        if part.is_symlink():
            raise ValueError('Refusing symlinked output')
        # Never truncate good chunks after an interrupted or damaged region.
        found=set()
        if part.exists():
            with part.open('rb') as f:
                for i,(_,n,_,_,ep,fp) in enumerate(doc['chunks']):
                    block=f.read(n)
                    if len(block)<n:
                        break
                    if sha(block)==(fp if exact else ep):
                        found.add(i)
                        details['local_stage_bytes']+=n
        # A repeated payload may decode differently with a different preview.
        # Recover its encoded bytes from a verified output chunk on demand.
        sources={}
        pos=0
        for i,(kind,n,bp,dp,ep,fp) in enumerate(doc['chunks']):
            h=dp if exact else bp
            key=(fp if exact else ep,n)
            if h and i in found:
                sources[h]=(None,pos,kind,n)
            elif h and key in offsets:
                sources[h]=(old,offsets[key],kind,n)
            pos+=n
        largest=0
        scheduled=set()
        for i,(kind,n,bp,dp,ep,fp) in enumerate(doc['chunks']):
            if i in found:
                continue
            if restored or (fp if exact else ep,n) in offsets:
                details['reused_revision_bytes']+=n
                continue
            h=dp if exact else bp
            if not h or h in sources or h in scheduled:
                continue
            scheduled.add(h)
            amount=sizes(kind,n)[int(exact)]
            incoming=folder/(h+'.incoming')
            if incoming.is_symlink():
                raise ValueError('Refusing symlinked transfer')
            offset=incoming.stat().st_size if incoming.exists() else 0
            if offset>amount:
                raise ValueError('Oversized incoming data')
            largest=max(largest,amount)
            details['remaining_payload_upper_bound']+=amount
            details['remaining_payload_bytes']+=amount-offset
            details['unique_requests']+=int(offset<amount)
            details['resumed_bytes']+=offset
        # Count model growth plus one in-flight chunk. A partial's apparent
        # size may include sparse holes, so credit verified bytes only.
        details['extra_disk_upper_bound']=total-details['local_stage_bytes']+largest
        if plan:
            return details
        if ledger.limit is not None and ledger.spent+details['remaining_payload_bytes']>ledger.limit:
            raise BudgetExceeded('Stage exceeds budget. No weights requested.')
        if details['extra_disk_upper_bound']>shutil.disk_usage(folder).free:
            raise OSError('Insufficient disk for GGUF receiver')
        with part.open('r+b' if part.exists() else 'w+b') as out:
            for i,(kind,n,bp,dp,ep,fp) in enumerate(doc['chunks']):
                pos=out.tell()
                want=fp if exact else ep
                if i in found:
                    out.seek(pos+n)
                else:
                    b,d=sizes(kind,n)
                    incoming=None
                    h=dp if exact else bp
                    if restored:
                        restored.seek(pos)
                        data=decode(kind,n,split(restored.read(n),kind)[0])
                    elif (want,n) in offsets:
                        old.seek(offsets[want,n])
                        data=old.read(n)
                    else:
                        payload=None
                        if h in sources:
                            stream,start,layout,length=sources[h]
                            reader=stream or out
                            reader.seek(start)
                            payload=split(reader.read(length),layout)[int(exact)]
                            out.seek(pos)
                            if sha(payload)!=h:
                                raise ValueError('Reused payload digest mismatch')
                        elif h:
                            payload,incoming=blob(reg,folder,h,d if exact else b,ledger)
                        if exact:
                            lower.seek(pos)
                            data=decode(kind,n,lower.read(n),payload)
                        else:
                            data=decode(kind,n,payload)
                    if len(data)!=n or sha(data)!=want:
                        raise ValueError('Decoded chunk mismatch')
                    out.write(data)
                    if h:
                        sources[h]=(None,pos,kind,n)
                    if incoming:
                        out.flush()
                        incoming.unlink()
                report(out.tell(),total)
            out.truncate()
            out.flush()
            os.fsync(out.fileno())
        if digest(part)!=doc[stage]:
            raise ValueError('Final digest mismatch')
        os.replace(part,dest)
        return dest,ledger.spent
