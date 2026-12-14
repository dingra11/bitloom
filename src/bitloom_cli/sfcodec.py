"""Bitloom 0.1. A nested 3/4/8-bit, streaming NumPy reference codec."""
import hashlib
import json
import math
import os
import tempfile
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import urlopen

import numpy as np

STAGES = (3, 4, 8)
FILES = {3: "base.sf3", 4: "plus1.sf4", 8: "plus4.sf8"}
ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json", "LICENSE", "alphabet.json")
INDEX = "manifest.json"
CHUNK = 1 << 20
LEVELS = 32768


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def block(x, group):
    # One half-precision magnitude per group. The sender uses exactly the
    # same rounded scale as the receiver, including for all-zero blocks.
    x = np.asarray(x, dtype=np.float32).reshape(-1, group)
    if not np.isfinite(x).all() or np.abs(x).max() > 65504:
        raise ValueError("Expected finite weights within FP16 scale range")
    scale = np.abs(x).max(axis=1).astype("<f2")
    denom = np.where(scale == 0, 1., scale.astype("f4"))
    y = np.clip(x / denom[:, None], -1, 1).ravel()
    return scale, y


def learn(sample):
    """Lloyd quantization of magnitudes with nested 4 -> 8 -> 128 bins."""
    # Fit a small per-matrix histogram. The tiny prior covers empty bins.
    v = np.rint(np.abs(sample) * LEVELS).astype(np.int32)
    h = np.bincount(v, minlength=LEVELS+1).astype("f8") + 1e-6
    mass = np.r_[0., h.cumsum()]
    moment = np.r_[0., (h*np.arange(len(h))).cumsum()]

    def lloyd(edges, k):
        a, b = edges[:-1, None], edges[1:, None]
        grid = np.rint(a+(b-a)*np.linspace(0, 1, k+1)).astype(int)
        if np.any(np.diff(grid, axis=1) < 1):
            raise RuntimeError("Quantization interval too small")
        # Leave enough positions for the finer tiers, including degenerate data.
        reserve = {4: 32, 2: 16, 16: 1}[k]
        for _ in range(30):
            c = np.diff(moment[grid], axis=1) / np.diff(mass[grid], axis=1)
            mid = np.floor((c[:, :-1]+c[:, 1:])/2).astype(int)+1
            for j in range(1, k):
                grid[:, j] = np.clip(mid[:, j-1], grid[:, j-1]+reserve,
                                     grid[:, -1]-(k-j)*reserve)
        c = np.diff(moment[grid], axis=1) / np.diff(mass[grid], axis=1)
        return np.r_[grid[:, :-1].ravel(), grid[-1,-1]], (c.ravel()/LEVELS).astype("<f4")

    edges = np.array([0, LEVELS+1])
    books = {}
    for bits, k in zip(STAGES, (4, 2, 16)):
        edges, centers = lloyd(edges, k)
        books[bits] = np.r_[centers, -centers].astype("<f4")
    # Codes have sign as their high bit. Every prefix names a coarser bin.
    return books, np.repeat(np.arange(128, dtype="u1"), np.diff(edges))


def encode_codes(q):
    """MSB-first 3-bit base, one more bit, then low nibbles."""
    assert q.ndim == 1 and q.size % 8 == 0 and q.dtype == np.uint8
    def plane(i):
        return np.packbits((q >> i) & 1).tobytes()
    return (plane(7)+plane(6)+plane(5), plane(4),
            (((q[::2] & 15) << 4) | (q[1::2] & 15)).tobytes())


def decode_codes(parts, n):
    if len(parts) not in (1, 2, 3) or n % 8:
        raise ValueError("Invalid stage or group alignment")
    high = np.unpackbits(np.frombuffer(parts[0], dtype="u1")).reshape(3,n)
    q = (high[0] << 2) | (high[1] << 1) | high[2]
    if len(parts) >= 2:
        q = (q << 1) | np.unpackbits(np.frombuffer(parts[1], dtype="u1"))
    if len(parts) == 3:
        lo = np.frombuffer(parts[2], dtype="u1")
        q <<= 4
        q[::2] |= lo >> 4
        q[1::2] |= lo & 15
    return q


def pack(folder, tensors, assets, info, group=64, report=False, *, pad=False):
    """Consume (name, numpy array) pairs once. All two-dimensional weights are coded."""
    if group not in (64,128):
        raise ValueError("Choose groups of 64 or 128")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Use a new empty directory for each package")
    if not set(assets).issubset(ASSETS):
        raise ValueError("Unrecognized metadata file")
    for n, data in assets.items():
        (folder/n).write_bytes(data)
    params = []
    seen = set()
    with ExitStack() as stack:
        out = {b:stack.enter_context((folder/f).open("wb")) for b,f in FILES.items()}
        for index, (name, x) in enumerate(tensors):
            if name in seen or x.size == 0:
                raise ValueError("Invalid parameter "+name)
            seen.add(name)
            rec = {"name":name, "shape":list(x.shape)}
            params.append(rec)
            if x.ndim != 2:
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite parameter "+name)
                out[3].write(np.asarray(x, dtype="<f4").tobytes())
                continue
            rows, width = x.shape
            if width % group and not pad:
                raise ValueError(f"{name} width {width} must be divisible by {group}")
            padding = -width % group
            if padding:
                rec['storage_width'] = width + padding
            def tile(rows):
                a = x[rows]
                return np.pad(a, ((0,0),(0,padding))) if padding else a
            # Distribute sampled rows across the entire matrix.
            stride = max(1, math.ceil(x.size/(1<<19)))
            _, sample = block(tile(slice(None,None,stride)), group)
            books, table = learn(sample)
            for b in STAGES:
                out[b].write(books[b].tobytes())
            for i in range(0, rows, 512):
                scales, y = block(tile(slice(i,i+512)), group)
                q = table[np.rint(np.abs(y)*LEVELS).astype(np.int32)]
                q |= np.signbit(y).astype("u1") << 7
                out[3].write(scales.tobytes())
                for b, part in zip(STAGES, encode_codes(q)):
                    out[b].write(part)
            if report and (index % 15 == 0 or rows > 100000):
                print("Packed", index+1, name, flush=True)
    meta = {}
    for f in sorted(folder.iterdir()):
        meta[f.name] = {"bytes":f.stat().st_size, "sha256":digest(f)}
    fmt = "sf-padded-v1" if any("storage_width" in p for p in params) else "sf-nested-v1"
    manifest = {"format":fmt,"group":group,"info":info,
                "parameters":params,"files":meta}
    (folder/INDEX).write_text(json.dumps(manifest, separators=(",",":")))
    return sizes(folder)


def read_index(folder):
    m = json.loads((Path(folder)/INDEX).read_bytes())
    if m["format"] not in ("sf-nested-v1","sf-padded-v1","sf-priority-v1","sf-adaptive-v2","sf-row-v3") or m["group"] not in (64,128):
        raise ValueError("Unsupported Bitloom format")
    if not set(FILES.values()) <= m["files"].keys() <= set(ASSETS).union(FILES.values()):
        raise ValueError("Unknown or missing file")
    return m


def needed(m, bits):
    if bits not in STAGES:
        raise ValueError("Choose 3, 4 or 8")
    return [f for f in m["files"] if f not in FILES.values()] + [
        FILES[b] for b in STAGES if b <= bits]


def sizes(folder):
    m = read_index(folder)
    overhead = (Path(folder)/INDEX).stat().st_size
    return {b:overhead+sum(m["files"][f]["bytes"] for f in needed(m,b)) for b in STAGES}


def verified(path, entry):
    return (path.is_file() and path.stat().st_size == entry["bytes"]
            and digest(path) == entry["sha256"])


def verify(folder, bits):
    folder = Path(folder)
    m = read_index(folder)
    for name in needed(m,bits):
        if not verified(folder/name, m["files"][name]):
            raise ValueError(f"Missing, truncated or corrupt file: {name}")
    return m


def _exact(f, n):
    data = f.read(n)
    if len(data) != n:
        raise EOFError("Truncated tensor in "+f.name)
    return data


def unpack(folder, bits):
    """Yield (name, shape, first row, array) for each decoded chunk."""
    m = verify(folder, bits)
    if m["format"]=="sf-priority-v1" and bits!=3:
        from .priority import unpack as priority_unpack
        yield from priority_unpack(folder,bits,m)
        return
    if m["format"] in ("sf-adaptive-v2","sf-row-v3"):
        from .adaptive import unpack2
        yield from unpack2(folder,bits,m)
        return
    group = m["group"]
    with ExitStack() as s:
        fs = {b:s.enter_context((Path(folder)/FILES[b]).open("rb"))
              for b in STAGES if b <= bits}
        for p in m["parameters"]:
            name, shape = p["name"], tuple(p["shape"])
            if len(shape) != 2:
                a = np.frombuffer(_exact(fs[3], 4*math.prod(shape)), "<f4")
                yield name, shape, None, a.reshape(shape).copy()
                continue
            rows, logical = shape
            width = p.get('storage_width', logical)
            if width != logical + (-logical % group) or width % group:
                raise ValueError("Invalid group alignment")
            for b,f in fs.items():
                lut = np.frombuffer(_exact(f,4*(1<<b)), "<f4")
            for i in range(0,rows,512):
                n = min(rows-i,512)*width
                scales = np.frombuffer(_exact(fs[3], 2*(n//group)), "<f2")
                parts = [_exact(f, n*extra//8) for f,extra in zip(fs.values(),(3,1,4))]
                ids = decode_codes(parts,n)
                x = lut[ids].reshape(-1,group)
                x *= scales[:,None]
                yield name, shape, i, x.reshape(-1,width)[:,:logical]
        if any(f.read(1) for f in fs.values()):
            raise ValueError("Unexpected trailing data")


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):
        pass


@contextmanager
def local_publisher(folder):
    """Loopback HTTP for a reproducible publisher/client test on one machine."""
    with ThreadingHTTPServer(("127.0.0.1",0),partial(Quiet,directory=str(folder))) as h:
        worker = Thread(target=h.serve_forever, args=(.05,), daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{h.server_port}"
        finally:
            h.shutdown()
            worker.join()


def fetch(url, target, bits, expected_hash=None, profile=None):
    """Download missing files only. Restart an interrupted file, retain complete files."""
    from urllib.parse import urlsplit
    parsed = urlsplit(url)
    if not (parsed.scheme == "https" or
            (parsed.scheme == "http" and parsed.hostname in ("127.0.0.1","localhost"))):
        raise ValueError("Use HTTPS or a local test server")
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    new = []
    def get(name, entry=None):
        path = target/name
        if path.exists() and (entry is None or verified(path,entry)):
            return
        limit = entry["bytes"] if entry else 16 * 1024 * 1024
        if not isinstance(limit,int) or not 0 <= limit <= 8 * 1024**3:
            raise ValueError("Invalid transfer length")
        with tempfile.NamedTemporaryFile(dir=target,delete=False) as dst:
            temp = Path(dst.name)
        try:
            with urlopen(url.rstrip("/")+"/"+name,timeout=90) as src, temp.open("wb") as dst:
                while True:
                    data = src.read(min(CHUNK, limit+1))
                    if not data:
                        break
                    limit -= len(data)
                    if limit < 0:
                        raise ValueError("Transfer too large: "+name)
                    dst.write(data)
            if entry is not None and not verified(temp,entry):
                raise ValueError("Bad transfer: "+name)
            if entry is None and expected_hash is not None and digest(temp)!=expected_hash:
                raise ValueError("Unexpected manifest hash")
            os.replace(temp,path)
        finally:
            temp.unlink(missing_ok=True)
        new.append(name)

    if profile is not None and bits != 3:
        raise ValueError("Corrections are for tier 3 only")
    get(INDEX)
    if expected_hash is not None and digest(target/INDEX) != expected_hash:
        raise ValueError("Manifest mismatch. Check the origin and use a separate cache per model.")
    m = read_index(target)
    for f in needed(m,bits):
        get(f,m["files"][f])
    counts = sizes(target)
    if profile is not None:
        if digest(target/FILES[3]) != profile["base_sha256"]:
            raise ValueError("Profile does not match the base")
        for name, entry in sidecars(profile).items():
            get(name,entry)
            counts[3] += entry["bytes"]
    return dict(bits=bits, added=new, delta_bytes=sum((target/f).stat().st_size for f in new),
                required_bytes=counts[bits], full_bytes=counts[8],
                fraction=counts[bits]/counts[8], seconds=round(time.monotonic()-started,4))

def sidecars(profile):
    """The profile travels with the client. It never supplies arbitrary paths."""
    entries = profile["corrections"]
    if set(entries) not in ({"adapter.npz"}, {"adapter.npz","offset.bin"}):
        raise ValueError("Invalid correction names")
    if "offset.bin" in entries and entries["offset.bin"]["bytes"] != 16:
        raise ValueError("Wrong calibration size")
    return entries


def verify_profile(folder, profile):
    folder = Path(folder)
    if digest(folder/FILES[3]) != profile["base_sha256"]:
        raise ValueError("Profile does not match the base")
    for name,entry in sidecars(profile).items():
        if not verified(folder/name,entry):
            raise ValueError("Missing or corrupt correction: "+name)
