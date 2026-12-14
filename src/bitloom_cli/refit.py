"""Publisher-only search over group scales with frozen nested codebooks."""
from contextlib import ExitStack
from pathlib import Path
import json
import shutil
import numpy as np
from . import sfcodec as c, priority

GRID = (1., 1.02, 1.04, 1.07, 1.10, 1.14, 1.20)


def fit(blocks, importance, mask, books, table):
    x = np.asarray(blocks, dtype='f4').reshape(-1, 64)
    importance = np.broadcast_to(np.asarray(importance, dtype='f4'), x.shape)
    if mask.shape != (len(x),) or mask.dtype != np.bool_:
        raise ValueError('Expected one flag per group')
    if not np.isfinite(importance).all() or (importance < 0).any():
        raise ValueError('Invalid activation weights')
    base, _ = c.block(x, 64)
    six = books[8].reshape(64, 4).mean(1)
    scales = base.copy()
    codes = np.empty(x.shape, dtype='u1')
    idx = np.zeros(len(x), dtype='u1')
    best = np.full(len(x), np.inf)
    for j, multiplier in enumerate(GRID):
        s = np.minimum(base.astype('f4') * multiplier, 65504).astype('<f2')
        a = s.astype('f4')[:, None]
        y = x / np.where(a == 0, 1., a)
        q = table[np.rint(np.minimum(np.abs(y), 1.) * c.LEVELS).astype('i4')]
        q |= np.signbit(x).astype('u1') << 7
        decode = books[4][q >> 4]
        decode[mask] = six[q[mask] >> 2]
        cost = (((x - decode*a)**2)*importance).sum(1, dtype='f8')
        if not np.isfinite(cost).all():
            raise ValueError('Invalid reconstruction error')
        improve = cost < best
        best[improve] = cost[improve]
        idx[improve] = j
        scales[improve] = s[improve]
        codes[improve] = q[improve]
        if not j:
            original = float(best.sum())
    return scales, codes.ravel(), np.bincount(idx, minlength=len(GRID)), original, float(best.sum())


def refit(origin, target, weights, energy, mask):
    """Preserve mask and byte count. Refit a *new* origin before scheduling."""
    origin, target = Path(origin), Path(target)
    m = c.verify(origin, 8)
    if m['format'] != 'sf-nested-v1' or m['group'] != 64:
        raise ValueError('Only aligned group-64 packages supported')
    if mask.dtype != np.bool_ or mask.shape != (sum(n for _, _, n in priority._tiles(m)),):
        raise ValueError('Invalid mask')
    target.mkdir(parents=True, exist_ok=False)
    for f in m['files']:
        if f not in c.FILES.values():
            shutil.copyfile(origin/f, target/f)
    pos = 0
    report = {}
    with ExitStack() as stack:
        streams = {k: stack.enter_context((target/f).open('wb')) for k,f in c.FILES.items()}
        readers = {k: stack.enter_context((origin/f).open('rb')) for k,f in c.FILES.items()}
        for p in m['parameters']:
            name = p['name']
            x = weights[name]
            if list(x.shape) != p['shape']:
                raise ValueError('Unexpected shape')
            if x.ndim != 2:
                streams[3].write(c._exact(readers[3], 4*x.size))
                continue
            stride = max(1, (x.size + (1<<19)-1)//(1<<19))
            books, table = c.learn(c.block(x[::stride], 64)[1])
            for k, stream in streams.items():
                payload = books[k].tobytes()
                if c._exact(readers[k], len(payload)) != payload:
                    raise ValueError('Codebook drift ' + name)
                stream.write(payload)
            rows, width = x.shape
            e = energy.get(name, np.ones(width, dtype='f4'))
            if e.shape != (width,) or not np.isfinite(e).all() or e.mean() <= 0:
                raise ValueError('Missing or invalid activation measurements')
            e = (e / e.mean()).reshape(-1, 64)
            hist = np.zeros(len(GRID), dtype='i8')
            old = new = 0.
            for i in range(0, rows, 512):
                tile = x[i:i+512]
                n = tile.size//64
                s, q, h, a, b = fit(tile, np.tile(e, (len(tile),1)), mask[pos:pos+n], books, table)
                hist += h
                old += a
                new += b
                pos += n
                streams[3].write(s.tobytes())
                readers[3].seek(s.nbytes, 1)
                for k, part in zip(c.STAGES, c.encode_codes(q)):
                    readers[k].seek(len(part), 1)
                    streams[k].write(part)
            report[name] = dict(hist=hist.tolist(), before=old, after=new)
        for k, f in c.FILES.items():
            if readers[k].tell() != m['files'][f]['bytes']:
                raise ValueError('Origin length mismatch')
    for f in c.FILES.values():
        m['files'][f]['sha256'] = c.digest(target/f)
    (target/c.INDEX).write_text(json.dumps(m, separators=(',', ':')))
    c.verify(target, 8)
    return report
