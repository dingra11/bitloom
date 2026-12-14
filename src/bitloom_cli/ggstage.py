"""Bitloom GGUF v1. The receiver keeps native GGUF layout at both stages."""
import argparse
import json
from pathlib import Path

import numpy as np
from .delivery import sha, atomic, check
from .sfcodec import digest

LIMIT = 8 << 20
# block bytes, offset of quant codes, number of code bytes, bit mask per plane
LAYOUT = {'Q6_K': (210, 0, 128, 0x33), 'Q8_0': (34, 2, 32, 3),
          'Q4_K': (144, 16, 128, 0x11)}
DEFAULT = 'qwen25-7b'
QWEN = dict(name='Qwen2.5 7B Instruct', size=3808391072,
    pin='a96b16179dc6cc9afdf0cf7a96a80c199cbd00b9be207c3465be21cb721cca5e',
    url='https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/'
        'bb5d59e06d9551d752d08b292a50eb208b07ab1f/qwen2.5-7b-instruct-q3_k_m.gguf')


def sizes(kind, n):
    if not 0 < n <= LIMIT:
        raise ValueError('Bad chunk size')
    if kind == 'raw':
        return n, 0
    width, _, count, _ = LAYOUT[kind]
    if n % width:
        raise ValueError('Incomplete block')
    delta = n // width * count // (2 if kind == 'Q6_K' else 4)
    return n - delta, delta


def split(data, kind):
    if kind == 'raw':
        return data, b''
    width, start, count, _ = LAYOUT[kind]
    a = np.frombuffer(data, np.uint8).reshape(-1, width)
    codes = a[:, start:start+count]
    rest = a[:, start+count:].tobytes() if not start else a[:, :start].tobytes()
    if kind == 'Q6_K':
        def fold(x):
            t = (x & 3) | ((x >> 2) & 12)
            return (t[:, ::2] | (t[:, 1::2] << 4)).tobytes()
        return rest + fold(codes >> 2), fold(codes)
    if kind == 'Q4_K':
        # Two 4-bit values per byte. Preserve the 16-byte block header.
        # Pack the two bits of each plane into four adjacent 2-bit slots.
        def plane(bit):
            v=((codes >> bit) & 1) | ((codes >> (bit+3)) & 2)
            return (v[:,0::4] | v[:,1::4]<<2 | v[:,2::4]<<4 | v[:,3::4]<<6).tobytes()
        return rest + b''.join(plane(i) for i in (1,2,3)),plane(0)
    high = codes >> 2
    low = codes & 3
    def pack(x):
        return (x[:, ::4] | (x[:, 1::4] << 2) | (x[:, 2::4] << 4) | (x[:, 3::4] << 6)).tobytes()
    return rest + b''.join(pack((high >> i) & 3) for i in (0, 2, 4)), pack(low)


def expand(kind, data, n, low=False):
    width, start, count, mask = LAYOUT[kind]
    rows = n // width
    out = np.zeros((rows, width), np.uint8)
    if not low:
        length = rows * (width-count)
        rest = np.frombuffer(data[:length], np.uint8).reshape(rows, -1)
        if start:
            out[:, :start] = rest
        else:
            out[:, count:] = rest
        data = data[length:]
    target = out[:, start:start+count]
    a = np.frombuffer(data, np.uint8)
    if kind == 'Q4_K':
        for i,packed in enumerate(a.reshape(-1,rows,32)):
            bit=i if low else i+1
            for j in range(4):
                v=packed >> (j*2)
                target[:,j::4] |= ((v & 1) | ((v & 2)<<3)) << bit
        if not low:
            # Choose the LSB toward the center of the 0..15 range.
            # Never alter scales, minimums or any transmitted bit.
            target |= ((target >> 3) & 0x11) ^ 0x11
        return out
    if kind == 'Q6_K':
        a = a.reshape(rows, -1)
        for i in range(2):
            t = a >> (4*i)
            target[:, i::2] = (t & 3) | ((t & 12) << 2)
    else:
        for i, plane in enumerate(a.reshape(-1, rows, count//4)):
            for j in range(4):
                target[:, j::4] |= ((plane >> (2*j)) & 3) << (2*i)
    if not low:
        target <<= 2
        # Midpoint of each 4-code bucket, alternating tie breaks.
        target[:, ::2] |= mask & 0x11
        target[:, 1::2] |= mask & 0x22
    return out


def decode(kind, n, base, delta=None):
    if kind == 'raw':
        return base
    if delta is None:
        return expand(kind, base, n).tobytes()
    width, start, count, mask = LAYOUT[kind]
    a = np.frombuffer(base, np.uint8).reshape(-1, width).copy()
    a[:, start:start+count] &= 255 ^ mask
    a |= expand(kind, delta, n, True)
    return a.tobytes()


def spans(path, *, compact=False):
    import gguf
    model = gguf.GGUFReader(str(path))
    if model.get_field('split.count') and model.get_field('split.count').contents() > 1:
        raise ValueError('Merge split GGUF shards before packing')
    end = 0
    for t in sorted(model.tensors, key=lambda t: t.data_offset):
        kind = t.tensor_type.name
        if kind not in LAYOUT or (kind=='Q4_K' and not compact):
            continue
        offset = int(t.data_offset)
        if offset < end:
            raise ValueError('Overlapping tensors')
        if offset > end:
            yield 'raw', offset-end
        yield kind, int(t.n_bytes)
        end = offset + int(t.n_bytes)
    if path.stat().st_size > end:
        yield 'raw', path.stat().st_size-end


def inspect_model(path):
    """Exact layout counts, before any chunk deduplication or indexing."""
    from collections import Counter
    path=Path(path)
    layouts=Counter()
    for kind,n in spans(path,compact=True):
        layouts[kind]+=n
    size=path.stat().st_size
    if sum(layouts.values())!=size or not size:
        raise ValueError('Inconsistent GGUF spans')
    profiles={}
    for name in ('standard','compact'):
        upgrade=0
        for kind,n in layouts.items():
            if kind=='raw' or (name=='standard' and kind=='Q4_K'):
                continue
            width=LAYOUT[kind][0]
            if n%width:
                raise ValueError('Incomplete GGUF block')
            upgrade+=n//width*sizes(kind,width)[1]
        profiles[name]=dict(supported=bool(upgrade),base_bytes=size-upgrade,
                            upgrade_bytes=upgrade,saving_percent=round(100*upgrade/size,3))
    return dict(model_bytes=size,layouts=dict(layouts),profiles=profiles,
                note='Before index and deduplication. Both local GGUF files are full size. '
                     'Compact is experimental. Accuracy depends on the model.')


def pack(path, registry, regions=None, report=lambda done,total: None, *, compact=False):
    import hashlib
    full, preview = hashlib.sha256(), hashlib.sha256()
    chunks = []
    with path.open('rb') as f:
        if f.read(4) != b'GGUF':
            raise ValueError('Expected a GGUF model')
        f.seek(0)
        total=path.stat().st_size
        regions=list(spans(path,compact=compact) if regions is None else regions)
        if not any(k in LAYOUT for k,_ in regions):
            raise ValueError('No eligible tensors for this profile. Run bitloom-gguf inspect first.')
        for kind, length in regions:
            unit = LAYOUT[kind][0] if kind != 'raw' else 1
            while length:
                n = min(length, LIMIT // unit * unit)
                data = f.read(n)
                if len(data) != n:
                    raise ValueError('Truncated GGUF')
                base, extra = split(data, kind)
                if (len(base), len(extra)) != sizes(kind, n):
                    raise ValueError('Chunk layout mismatch')
                early = decode(kind, n, base)
                if extra and decode(kind, n, early, extra) != data:
                    raise ValueError('Lossless reconstruction failed')
                for blob in (base, extra):
                    if blob:
                        dest = registry / sha(blob)
                        if not dest.exists() or digest(dest) != dest.name:
                            atomic(dest, blob)
                full.update(data)
                preview.update(early)
                chunks.append([kind, n, sha(base), sha(extra) if extra else None, sha(early), sha(data)])
                length -= n
                report(f.tell(),total)
        if f.read(1) or not any(c[3] for c in chunks):
            raise ValueError('No complete supported refinement stream')
    meta = dict(format='bl-gguf-1', preview=preview.hexdigest(), exact=full.hexdigest(), chunks=chunks)
    raw = json.dumps(meta, separators=(',', ':')).encode()
    if len(raw) > LIMIT:
        raise ValueError('Manifest too large')
    atomic(registry / sha(raw), raw)
    return sha(raw)


def receive(reg, pin, folder, exact=False, report=lambda done,total: None, **options):
    from .ggtransfer import transfer
    return transfer(reg, pin, folder, exact, report, **options)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    a = sub.add_parser('pack')
    a.add_argument('model', type=Path)
    a.add_argument('registry', type=Path)
    a.add_argument('--compact',action='store_true',help='Experimental Q4_K preview. May reduce quality.')
    a = sub.add_parser('inspect',help='Check GGUF eligibility and byte counts offline')
    a.add_argument('model',type=Path)
    a = sub.add_parser('serve', help='Serve one private manifest on loopback')
    a.add_argument('registry', type=Path)
    a.add_argument('pin')
    a.add_argument('--port',type=int,default=8787)
    for name in ('preview','exact'):
        a = sub.add_parser(name)
        a.add_argument('registry')
        a.add_argument('pin')
        a.add_argument('folder', type=Path)
        a.add_argument('--reuse-pin', help='Cached previous manifest at the same stage')
        a.add_argument('--max-bytes', type=int, help='Maximum registry response-body bytes')
        a.add_argument('--plan', action='store_true', help='Inspect metadata without fetching weights')
    args = p.parse_args()
    if args.action == 'inspect':
        print(json.dumps(inspect_model(args.model),indent=2))
    elif args.action == 'serve':
        from .ggorigin import origin
        http,link=origin(args.registry,args.pin,args.port)
        print(link,flush=True)
        with http:
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                pass
    elif args.action == 'pack':
        print(pack(args.model, args.registry, compact=args.compact))
    else:
        result = receive(args.registry, args.pin, args.folder, args.action=='exact',
                         reuse_pin=args.reuse_pin, max_bytes=args.max_bytes, plan=args.plan)
        if args.plan:
            print(json.dumps(result,indent=2))
            return
        path, spent = result
        print(path, spent, 'payload bytes')
