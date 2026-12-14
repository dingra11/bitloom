"""Direct public GGUF receiver. Accept a reconstructed file only after full SHA-256."""

import argparse, json, os, re, shutil, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from contextlib import contextmanager
from . import bundle, hub as h
from .hub import need, MiB
from .client import Model

DEFAULT = Path.home() / ".cache" / "bitloom" / "studio" / "direct"
CHUNK = 16 * MiB
ORDER = (
    "F32",
    "F16",
    "FP16",
    "BF16",
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "Q5_K_S",
    "Q5_1",
    "Q5_0",
    "Q4_K_M",
    "Q4_K_S",
    "Q4_1",
    "Q4_0",
    "Q3_K_L",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K",
)


def size(value):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]?I?B)?", str(value).strip().upper())
    need(m and m[2] != "IB", "Expected a nonnegative byte count, MB, GB or GiB")
    u = m[2] or "B"
    n = Decimal(m[1]) * (1024 if "I" in u else 1000) ** "BKMGT".index(u[0])
    need(n == int(n), "Expected whole bytes")
    return int(n)


def label(spec):
    name = spec["file"].upper()
    return next(
        (
            q
            for q in ORDER
            if re.search(r"(?:^|[-_.])" + q + r"(?:\.MERGED)?\.GGUF$", name)
        ),
        None,
    )


def space(spec):
    return (1 if len(spec["parts"]) == 1 else 2) * spec["size"] + 32 * MiB


def ram_ceiling():
    try:
        n = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        if n > 0:
            return n * 7 // 10
    except (AttributeError, OSError, ValueError):
        pass
    return None


def select(
    inv,
    max_download,
    *,
    file=None,
    quant=None,
    min_bits=4,
    max_ram=None,
    max_disk=None,
    auto=True
):
    cap = size(max_download)
    ram = size(max_ram) if max_ram is not None else None
    disk = size(max_disk) if max_disk is not None else None
    need(type(min_bits) == int and 1 <= min_bits <= 32, "Invalid precision floor")

    def fits(s):
        return (ram is None or s["size"] <= ram) and (disk is None or space(s) <= disk)

    if file or quant or not auto:
        s = bundle.choose(inv, file=file, quant=quant)
        need(fits(s), "Selected file exceeds RAM or disk planning limit")
        return s
    if ram is None:
        ram = ram_ceiling()
    candidates = []
    for s in bundle.candidates(inv):
        q = label(s)
        if (
            q
            and int(re.search(r"\d+", q)[0]) >= min_bits
            and fits(s)
            and s["size"] <= cap
        ):
            candidates.append((ORDER.index(q), s["size"], s["file"], s))
    need(
        candidates,
        "No eligible published GGUF fits. Try a different budget or explicit variant.",
    )
    return min(candidates)[-1]


def plan(repo, *, max_download, revision=None, selection_sha256=None, **kw):
    inv = h.discover(repo, revision)
    s = select(inv, max_download, **kw)
    need(selection_sha256 in (None, s["pin"]), "Selection digest changed")
    return dict(
        variant=s,
        source_bytes=s["size"],
        metadata_bytes=inv["metadata_bytes"],
        disk_estimate=space(s),
        cold_fits_budget=s["size"] <= size(max_download),
        label=label(s),
    )


def header(path, arch=None):
    d = dict(inherit_arch=arch)
    with path.open("rb") as f:
        data = bytearray()
        while len(data) < h.HEADER_LIMIT:
            block = f.read(MiB)
            need(block, "Incomplete GGUF directory")
            data.extend(block)
            try:
                h.directory(bytes(data), path.stat().st_size, shard=d)
                return d
            except h.ShortHeader:
                pass
    raise ValueError("GGUF directory exceeds supported limit")


def ranges(old, new, start):
    if old["arch"] != new["arch"]:
        return []

    def mapping(d):
        return {
            raw: (d["start"] + off, n)
            for (_, raw), (off, _, n) in zip(d["tensors"], d["rows"], strict=True)
        }

    src = mapping(old)
    spans = []
    for raw, (pos, n) in sorted(mapping(new).items(), key=lambda item: item[1]):
        if raw in src and n >= MiB and pos + n > start and src[raw][1] == n:
            a = max(pos, start)
            spans.append((a, pos + n, src[raw][0] + a - pos))
    return spans


def work(begin, end, spans):
    for a, b, pos in spans + [(end, end, None)]:
        while begin < a:
            stop = min(a, begin + CHUNK)
            yield begin, stop, None
            begin = stop
        while begin < b:
            stop = min(b, begin + CHUNK)
            yield begin, stop, pos + begin - a
            begin = stop


def file_ok(path, n, digest):
    need(not path.is_symlink(), "Unsafe cache path")
    if not path.exists():
        return False
    need(
        path.is_file() and path.stat().st_size == n and h.g.digest(path) == digest,
        "Damaged cache entry. Quarantine it before retrying.",
    )
    return True


def download(p, path, budget, old, trace, progress):
    n = p["size"]
    url = h.address(p)
    tmp = path.with_suffix(".partial")
    need(not tmp.is_symlink(), "Unsafe partial file")
    start = tmp.stat().st_size if tmp.exists() else 0
    need(start <= n, "Oversized partial file")
    spent = 0
    spans = []

    def record(a, b, mode):
        if trace is not None:
            trace.append([p["file"], a, b, mode])
        if progress:
            progress(b, n)

    if start:
        record(0, start, "prefix")
    if old and start < n:
        source = header(old)
        with tmp.open("ab+") as out:
            out.seek(0)
            data = out.read(min(start, h.HEADER_LIMIT))
            out.seek(0, 2)
            while True:
                d = {}
                try:
                    if len(data) < 4:
                        raise h.ShortHeader
                    h.directory(data, n, shard=d)
                    break
                except h.ShortHeader:
                    end = min(n, start + MiB, h.HEADER_LIMIT)
                    need(
                        start < end and end - start + spent <= budget,
                        "Insufficient header budget or unsupported directory",
                    )
                    block = h.request(url, (start, end, n))
                    out.write(block)
                    spent += len(block)
                    data += block
                    record(start, end, "http")
                    start = end
        spans = ranges(source, d, start)
    need(
        spent + n - start - sum(b - a for a, b, _ in spans) <= budget,
        "Insufficient budget for missing ranges",
    )
    from contextlib import ExitStack

    with ExitStack() as stack:
        src = stack.enter_context(old.open("rb")) if spans else None
        out = stack.enter_context(tmp.open("ab"))
        pool = stack.enter_context(ThreadPoolExecutor(4))
        jobs = iter(work(start, n, spans))
        queue = []
        while True:
            while len(queue) < 4:
                item = next(jobs, None)
                if item is None:
                    break
                a, b, off = item
                queue.append(
                    (
                        a,
                        b,
                        off,
                        pool.submit(h.request, url, (a, b, n)) if off is None else None,
                    )
                )
            if not queue:
                break
            a, b, off, task = queue.pop(0)
            if task:
                block = task.result()
                spent += len(block)
            else:
                src.seek(off)
                block = src.read(b - a)
            need(len(block) == b - a and out.tell() == a, "Incomplete range")
            out.write(block)
            record(a, b, "http" if task else "cache")
        out.flush()
        os.fsync(out.fileno())
    if h.g.digest(tmp) != p["sha256"]:
        tmp.unlink()
        raise ValueError(
            "Target hash mismatch. Partial discarded. Retry separately without reuse."
        )
    tmp.replace(path)
    return spent


def assemble(s, paths, dest):
    rows = []
    for path in paths:
        rows.append(header(path, rows[0]["arch"] if rows else None))
    prefix, n, _ = bundle.merge(s, rows)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(prefix)
            for path, d in zip(paths, rows, strict=True):
                with path.open("rb") as src:
                    src.seek(d["start"])
                    shutil.copyfileobj(src, out, MiB)
                    out.write(bytes(d["padding"]))
            need(out.tell() == n, "Merged length mismatch")
            out.flush()
            os.fsync(out.fileno())
            out.close()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def lock(root):
    import fcntl

    with (root / "direct.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def install(
    spec, *, max_download, cache_dir=DEFAULT, reuse=None, trace=None, progress=None
):
    root = Path(cache_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    budget = size(max_download)
    ps = spec["parts"]
    pin = spec["pin"]
    need(
        ps
        and h.sha(h.canonical(ps)) == pin
        and sum(p["size"] for p in ps) == spec["size"],
        "Selection changed",
    )
    for p in ps:
        h.address(p)
        h.check(p["sha256"])
        need(type(p["size"]) == int and p["size"] >= 128, "Invalid size")
    paths = [root / (p["sha256"] + ".gguf") for p in ps]
    many = len(ps) > 1
    dest = root / (pin + ".merged.gguf") if many else paths[0]
    receipt = root / (pin + ".json")
    with lock(root):
        if many and receipt.is_file() and dest.exists():
            r = json.loads(receipt.read_bytes())
            if file_ok(dest, r["size"], r["sha256"]):
                return Model(dest, "direct", 0, r["sha256"])
        todo = []
        for p, path in zip(ps, paths, strict=True):
            if file_ok(path, p["size"], p["sha256"]):
                continue
            partial = path.with_suffix(".partial")
            need(not partial.is_symlink(), "Unsafe partial")
            missing = p["size"] - (partial.stat().st_size if partial.exists() else 0)
            need(missing >= 0, "Invalid partial size")
            todo.append((p, path, missing))
        old = None
        if reuse is not None and todo:
            old = Path(reuse.path if isinstance(reuse, Model) else reuse).resolve()
            need(
                not many
                and old.parent == root
                and old.suffix == ".gguf"
                and old.stem == h.g.digest(old),
                "Requires verified same-cache single file",
            )
            origin = root / (old.stem + ".origin")
            need(
                origin.is_file()
                and json.loads(origin.read_bytes())
                == [ps[0]["repo"], ps[0]["revision"]],
                "Different source revision",
            )
        missing = sum(t[2] for t in todo)
        need(old or missing <= budget, "Model exceeds budget")
        need(
            not (todo or many)
            or shutil.disk_usage(root).free
            >= missing + (spec["size"] if many else 0) + 32 * MiB,
            "Insufficient disk space",
        )
        spent = 0
        for p, path, _ in todo:
            spent += download(p, path, budget - spent, old, trace, progress)
        if many:
            assemble(spec, paths, dest)
            digest = h.g.digest(dest)
            h.atomic(
                receipt, h.canonical(dict(size=dest.stat().st_size, sha256=digest))
            )
        else:
            digest = ps[0]["sha256"]
            header(dest)
            h.atomic(
                root / (digest + ".origin"),
                h.canonical([ps[0]["repo"], ps[0]["revision"]]),
            )
        return Model(dest, "direct", spent, digest)


def load(repo, *, max_download, cache_dir=DEFAULT, reuse=None, **options):
    s = plan(repo, max_download=max_download, **options)["variant"]
    return install(s, max_download=max_download, cache_dir=cache_dir, reuse=reuse)


def offline(path, *, sha256):
    path = Path(path).expanduser().resolve()
    need(h.g.digest(path) == h.check(sha256), "Offline digest mismatch")
    header(path)
    return Model(path, "direct", 0, sha256)


def main(argv):
    a = argparse.ArgumentParser(prog="bitloom direct")
    a.add_argument("repo")
    for key in (
        "file",
        "revision",
        "quant",
        "selection-sha256",
        "max-ram",
        "max-disk",
        "reuse",
        "prompt",
    ):
        a.add_argument("--" + key)
    a.add_argument("--max-download", required=True)
    a.add_argument("--min-bits", type=int, default=4)
    a.add_argument("--cache-dir", default=DEFAULT)
    a.add_argument("--no-auto", dest="auto", action="store_false")
    a.add_argument("--plan", action="store_true")
    args = vars(a.parse_args(argv))
    preview = args.pop("plan")
    prompt = args.pop("prompt")
    extra = {k: args.pop(k) for k in ("cache_dir", "reuse")}
    r = plan(**args)
    if not preview:
        model = install(r["variant"], max_download=args["max_download"], **extra)
        r.update(
            path=str(model.path),
            sha256=model.sha256,
            downloaded_bytes=model.downloaded_bytes,
        )
        if prompt:
            r["answer"] = model.ask(prompt)
    print(json.dumps(r, indent=2))
