"""Public Hugging Face GGUF discovery and publisher-side streaming preparation."""

import json
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, HTTPRedirectHandler, build_opener
from .delivery import atomic, check, sha, _unique_fields
from . import ggstage as g

MiB = 1 << 20
API_LIMIT = 8 * MiB
HEADER_LIMIT = 16 * MiB
ID = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}/[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}")
REV = re.compile("[0-9a-f]{40}")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def repo_name(repo):
    need(
        isinstance(repo, str) and ID.fullmatch(repo) and ".." not in repo,
        "Use owner/repository",
    )
    return repo


def filename(name):
    need(
        isinstance(name, str)
        and len(name) <= 1024
        and name.lower().endswith(".gguf")
        and all(p not in ("", ".", "..") for p in name.split("/"))
        and "\\" not in name
        and name.isprintable(),
        "Invalid GGUF filename",
    )
    return name


class Restricted(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        host = u.hostname or ""
        need(
            u.scheme == "https"
            and u.username is None
            and u.port in (None, 443)
            and (
                host in ("huggingface.co", "hf.co")
                or host.endswith((".huggingface.co", ".hf.co"))
            ),
            "Refusing an untrusted file redirect",
        )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def request(url, span=None):
    headers = {
        "Accept-Encoding": "identity",
        "User-Agent": "Bitloom-public-model-inspector/1",
    }
    if span:
        start, end, total = span
        headers["Range"] = f"bytes={start}-{end - 1}"
    try:
        with build_opener(Restricted()).open(
            Request(url, headers=headers), timeout=90
        ) as r:
            need(
                r.headers.get("Content-Encoding", "identity") == "identity",
                "Unexpected content encoding",
            )
            if span:
                need(
                    r.status == 206
                    and r.headers.get("Content-Range")
                    == f"bytes {start}-{end - 1}/{total}",
                    "Range ignored or shifted. Full file refused.",
                )
                limit = end - start
            else:
                need(r.status == 200, "Unexpected metadata response")
                limit = API_LIMIT
            need(
                int(r.headers.get("Content-Length", limit)) <= limit,
                "Response exceeds limit",
            )
            data = r.read(limit + 1)
            need(
                len(data) <= limit and (not span or len(data) == limit),
                "Truncated or oversized response",
            )
            return data
    except HTTPError as exc:
        raise ValueError(
            f"Public model request failed (HTTP {exc.code}). Check access or repository."
        ) from None
    except (OSError, URLError):
        raise ValueError("Public model request failed. Check the connection.") from None


def discover(repo, revision=None):
    repo = repo_name(repo)
    need(
        revision is None or REV.fullmatch(revision), "Revision must be a full commit ID"
    )
    suffix = "/revision/" + revision if revision else ""
    raw = request("https://huggingface.co/api/models/" + repo + suffix + "?blobs=true")
    doc = json.loads(raw, object_pairs_hook=_unique_fields)
    need(
        doc.get("id", "").lower() == repo.lower()
        and not doc.get("private")
        and REV.fullmatch(doc.get("sha", ""))
        and revision in (None, doc["sha"]),
        "Unexpected repository or revision",
    )
    files = []
    names = set()
    safetensors = 0
    for row in doc.get("siblings", []):
        name = row["rfilename"]
        if name.lower().endswith(".safetensors"):
            safetensors += 1
        if not name.lower().endswith(".gguf"):
            continue
        filename(name)
        need(name not in names, "Duplicate filename")
        names.add(name)
        lfs = row.get("lfs") or {}
        pin = lfs.get("sha256")
        n = row.get("size")
        reason = None
        if re.search(r"-\d{5}-of-\d{5}\.gguf$", name, re.I):
            reason = (
                "Split GGUF"
                if type(n) == int
                and n == lfs.get("size")
                and n >= 128
                and re.fullmatch("[0-9a-f]{64}", pin or "")
                else "Missing size or SHA-256"
            )
        elif name.rsplit("/", 1)[-1].lower().startswith("mmproj"):
            reason = "Projector only"
        elif (
            type(n) != int
            or n < 128
            or n != lfs.get("size")
            or not re.fullmatch("[0-9a-f]{64}", pin or "")
        ):
            reason = "Missing size or SHA-256"
        files.append(dict(file=name, size=n, sha256=pin, excluded=reason))
    return dict(
        repo=repo,
        revision=doc["sha"],
        metadata_bytes=len(raw),
        files=files,
        safetensors_files=safetensors,
        progressive_ready=False,
        note="Source inventory only. A prepared Bitloom registry is required for progressive pulls.",
    )


def source(inventory, name):
    filename(name)
    for row in inventory["files"]:
        if row["file"] == name:
            need(not row["excluded"], row["excluded"])
            return dict(
                repo=inventory["repo"],
                revision=inventory["revision"],
                file=name,
                size=row["size"],
                sha256=check(row["sha256"]),
            )
    raise ValueError("File not present. Choose a single GGUF from the list.")


def address(info):
    need(REV.fullmatch(info["revision"]), "Invalid commit ID")
    return (
        "https://huggingface.co/"
        + repo_name(info["repo"])
        + "/resolve/"
        + info["revision"]
        + "/"
        + quote(filename(info["file"]))
    )


class ShortHeader(Exception):
    pass


def directory(data, total, *, shard=None):
    """Bounded GGUF v2/v3 directory reader. It never allocates tensor data."""
    import gguf

    pos = 0

    def take(n):
        nonlocal pos
        need(
            0 <= n <= HEADER_LIMIT and pos + n <= HEADER_LIMIT,
            "GGUF header exceeds limit",
        )
        if pos + n > len(data):
            raise ShortHeader
        off = pos
        pos += n
        return off

    def number(code):
        return struct.unpack_from("<" + code, data, take(struct.calcsize("<" + code)))[
            0
        ]

    def string():
        n = number("Q")
        i = take(n)
        return data[i : i + n].decode("utf-8")

    def value(t, want=False):
        types = {
            0: "B",
            1: "b",
            2: "H",
            3: "h",
            4: "I",
            5: "i",
            6: "f",
            7: "?",
            10: "Q",
            11: "q",
            12: "d",
        }
        if t in types:
            return number(types[t])
        if t == 8:
            if want:
                return string()
            take(number("Q"))
            return
        need(t == 9 and not want, "Unsupported GGUF metadata")
        element, count = number("I"), number("Q")
        if element == 8:
            need(count <= 1000000, "Too many strings")
            for _ in range(count):
                take(number("Q"))
        else:
            need(element in types, "Unsupported array")
            take(count * struct.calcsize("<" + types[element]))

    need(data[:4] == b"GGUF", "Expected GGUF")
    take(4)
    need(number("I") in (2, 3), "Expected little-endian GGUF v2/v3")
    tensors, fields = number("Q"), number("Q")
    need(0 < tensors <= 200000 and fields <= 100000, "Unreasonable directory size")
    meta = {}
    kept = []
    tensor_records = []
    for _ in range(fields):
        begin = pos
        key = string()
        need(key not in meta, "Duplicate metadata")
        meta[key] = value(
            number("I"),
            key
            in (
                "general.alignment",
                "general.architecture",
                "split.count",
                "split.no",
                "split.tensors.count",
                "general.type",
            ),
        )
        if shard is not None and not key.startswith("split."):
            kept.append(data[begin:pos])
    if shard is None:
        need(meta.get("split.count", 1) == 1, "Merge split files first")
    need(meta.get("general.type", "model") == "model", "Unsupported non-model file")
    alignment = meta.get("general.alignment", 32)
    need(
        type(alignment) == int
        and 1 <= alignment <= 4096
        and alignment & (alignment - 1) == 0,
        "Invalid alignment",
    )
    arch = meta.get("general.architecture", (shard or {}).get("inherit_arch"))
    need(
        isinstance(arch, str) and re.fullmatch("[a-zA-Z0-9_.-]{1,96}", arch),
        "Invalid architecture",
    )
    rows = []
    names = set()
    for _ in range(tensors):
        begin = pos
        key = string()
        need(key and key not in names, "Invalid tensor name")
        names.add(key)
        rank = number("I")
        need(1 <= rank <= 4, "Invalid rank")
        dims = [number("Q") for _ in range(rank)]
        kind = gguf.GGMLQuantizationType(number("I"))
        need(kind in gguf.GGML_QUANT_SIZES, "Unsupported GGUF tensor type")
        block, width = gguf.GGML_QUANT_SIZES[kind]
        need(min(dims) > 0 and dims[0] % block == 0, "Incomplete tensor block")
        n = math.prod(dims) // block * width
        if shard is not None:
            tensor_records.append((key, data[begin:pos]))
        offset = number("Q")
        need(offset % alignment == 0, "Unaligned tensor")
        rows.append((offset, kind.name, n))
    start = (pos + alignment - 1) // alignment * alignment
    end = start
    for offset, kind, n in sorted(rows):
        need(
            end <= start + offset and start + offset + n <= total,
            "Overlapping or truncated tensors",
        )
        end = start + offset + n
    if shard is not None:
        shard.update(
            meta=meta,
            fields=kept,
            tensors=tensor_records,
            rows=rows,
            start=start,
            alignment=alignment,
            version=data[4:8],
            arch=arch,
        )
    return arch, start, sorted(rows)


def regions(rows, start, size, compact):
    end = 0
    for offset, kind, n in rows:
        if kind not in g.LAYOUT or (kind == "Q4_K" and not compact):
            continue
        if start + offset > end:
            yield "raw", start + offset - end
        yield kind, n
        end = start + offset + n
    if end < size:
        yield "raw", size - end


def inspect(info, limit=HEADER_LIMIT, *, shard=None):
    size = info["size"]
    cap = min(HEADER_LIMIT, size // 2, limit)
    need(cap >= 64, "Header budget too small")
    data = b""
    url = address(info)
    for amount in (1 * MiB, 5 * MiB, 10 * MiB, HEADER_LIMIT):
        end = min(amount, cap)
        if end <= len(data):
            break
        data += request(url, (len(data), end, size))
        try:
            arch, start, rows = directory(data, size, shard=shard)
            break
        except ShortHeader:
            if end >= cap:
                raise ValueError("Header exceeds inspection budget") from None
    else:
        raise ValueError("Could not inspect GGUF layout")
    layouts = {}
    for _, kind, n in rows:
        layouts[kind] = layouts.get(kind, 0) + n
    plans = {}
    for compact in (False, True):
        spans = list(regions(rows, start, size, compact))
        extra = sum(
            n // g.LAYOUT[k][0] * g.sizes(k, g.LAYOUT[k][0])[1]
            for k, n in spans
            if k != "raw"
        )
        plans["compact" if compact else "standard"] = dict(
            eligible=bool(extra), base_bytes=size - extra, upgrade_bytes=extra
        )
    result = dict(
        source=info,
        architecture=arch,
        tensor_count=len(rows),
        layouts=layouts,
        header_end=start,
        prefix_bytes=len(data),
        prefix_sha256=sha(data),
        profiles=plans,
        scope="Header estimate only. No inference or full-source integrity claim.",
    )
    return result, data, rows


class Input:
    """Sequential source for the existing GGUF encoder, with bounded range prefetch."""

    def __init__(self, info, prefix):
        self.info = info
        self.prefix = prefix
        self.pos = 0
        self.block = b""
        self.trace = [[0, len(prefix)]]

    def stat(self):
        return SimpleNamespace(st_size=self.info["size"])

    def open(self, mode):
        need(mode == "rb", "Read only")
        return self

    def __enter__(self):
        from concurrent.futures import ThreadPoolExecutor

        self.pool = ThreadPoolExecutor(3)
        self.queue = []
        self.next = len(self.prefix)
        return self

    def __exit__(self, *args):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def tell(self):
        return self.pos

    def seek(self, offset):
        need(offset == 0 and self.pos == 4, "Unexpected seek")
        self.pos = 0

    def read(self, n):
        if self.pos == 0 and n == 4:
            self.pos = 4
            return self.prefix[:4]
        size = self.info["size"]
        if self.pos == size:
            return b""
        if self.pos == 0:
            self.block = self.prefix
        while len(self.block) < n and self.pos + len(self.block) < size:
            while self.next < size and len(self.queue) < 3:
                end = min(size, self.next + 16 * MiB)
                span = (self.next, end, size)
                self.queue.append(
                    (span, self.pool.submit(request, address(self.info), span))
                )
                self.next = end
            span, future = self.queue.pop(0)
            self.block += future.result()
            self.trace.append(list(span[:2]))
        data = self.block[:n]
        self.block = self.block[len(data) :]
        self.pos += len(data)
        return data


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def prepare(info, root, max_bytes, compact=False, local=None):
    """Publisher operation only. A bad source cannot create a committed catalog."""
    root = Path(root)
    need(type(max_bytes) == int and max_bytes >= 0, "Invalid publisher budget")
    check(info["sha256"])
    root.mkdir(parents=True, exist_ok=True)
    marker = root / "receipts" / (sha(canonical([info, compact])) + ".json")
    if marker.is_file():
        saved = json.loads(marker.read_bytes())
        need(saved["source"] == info, "Changed receipt")
        verify_entry(root, saved)
        return dict(entry=saved, source_bytes=0, source_ranges=[])
    need(
        shutil.disk_usage(root).free >= info["size"] + 32 * MiB,
        "Not enough space for registry",
    )
    if local is None:
        need(max_bytes >= info["size"], "Budget below the complete publisher input")
        layout, prefix, rows = inspect(info)
        spans = regions(rows, layout["header_end"], info["size"], compact)
        stream = Input(info, prefix)
    else:
        stream = Path(local)
        need(
            stream.is_file()
            and stream.stat().st_size == info["size"]
            and g.digest(stream) == info["sha256"],
            "Local file does not match the source pin",
        )
        layout = g.inspect_model(stream)
        spans = None
    selected = "compact" if compact else "standard"
    need(
        layout["profiles"][selected]["upgrade_bytes"] > 0,
        "No eligible tensors for this profile",
    )
    need(
        not compact or "Q4_K" in layout["layouts"],
        "Use standard for a file without Q4_K",
    )
    with tempfile.TemporaryDirectory(dir=root) as temp:
        tmp = Path(temp)
        pin = g.pack(stream, tmp, regions=spans, compact=compact)
        entry = dict(source=info, profile=selected, pin=pin)
        manifest = verify_entry(tmp, entry)
        for h in {row[i] for row in manifest["chunks"] for i in (2, 3) if row[i]}:
            (tmp / h).replace(root / h)
        (tmp / pin).replace(root / pin)
        atomic(marker, canonical(entry))
    if local is not None:
        return dict(entry=entry, source_bytes=0, source_ranges=[], inspection=layout)
    return dict(
        entry=entry,
        source_bytes=stream.tell(),
        source_ranges=stream.trace,
        inspection=layout,
    )


def verify_entry(root, entry):
    from .ggtransfer import local_meta

    manifest = local_meta(root / check(entry["pin"]), entry["pin"])
    match(manifest, entry)
    for h in {row[i] for row in manifest["chunks"] for i in (2, 3) if row[i]}:
        path = root / h
        need(not path.is_symlink() and g.digest(path) == h, "Invalid registry blob")
    return manifest


def match(manifest, entry):
    need(
        manifest["exact"] == entry["source"]["sha256"]
        and sum(c[1] for c in manifest["chunks"]) == entry["source"]["size"],
        "Source digest or size mismatch",
    )
    compact = any(c[0] == "Q4_K" for c in manifest["chunks"])
    need(compact == (entry["profile"] == "compact"), "Preview profile mismatch")


def decode_catalog(raw, pin):
    need(0 < len(raw) <= API_LIMIT and sha(raw) == check(pin), "Invalid catalog digest")
    obj = json.loads(raw, object_pairs_hook=_unique_fields)
    need(
        isinstance(obj, dict) and obj.get("format") == "bitloom-catalog-v1",
        "Expected a Bitloom catalog",
    )
    entries = obj.get("entries")
    need(isinstance(entries, list) and 0 < len(entries) <= 2048, "Invalid catalog size")
    seen = set()
    for item in entries:
        need(
            isinstance(item, dict) and set(item) == {"source", "profile", "pin"},
            "Invalid catalog entry",
        )
        info = item["source"]
        need(
            isinstance(info, dict)
            and set(info) == {"repo", "revision", "file", "size", "sha256"},
            "Invalid catalog source",
        )
        address(info)
        check(info["sha256"])
        check(item["pin"])
        need(
            item["profile"] in ("standard", "compact")
            and type(info["size"]) == int
            and info["size"] > 0,
            "Invalid catalog row",
        )
        key = (info["repo"], info["revision"], info["file"], item["profile"])
        need(key not in seen, "Duplicate entry")
        seen.add(key)
    return entries


def index(root):
    root = Path(root).resolve()
    entries = [
        json.loads(path.read_bytes())
        for path in sorted((root / "receipts").glob("*.json"))
    ]
    raw = canonical(dict(format="bitloom-catalog-v1", entries=entries))
    pin = sha(raw)
    for row in decode_catalog(raw, pin):
        verify_entry(root, row)
    atomic(root / pin, raw)
    return str(root) + "#" + pin


def serve(root, pin, port=0, record=lambda *args: None):
    from .ggorigin import serve_keys

    root = Path(root)
    allowed = {check(pin)}
    for item in decode_catalog((root / pin).read_bytes(), pin):
        m = verify_entry(root, item)
        allowed.add(item["pin"])
        allowed.update(h for row in m["chunks"] for h in row[2:4] if h)
    return serve_keys(root, pin, allowed, port, record)


def catalog(link, cache, max_bytes=None):
    from .delivery import read, Ledger, BudgetExceeded
    from .ggorigin import connection

    reg, pin = connection(link)
    ledger = Ledger(max_bytes)
    dest = Path(cache) / ("catalog-" + pin + ".json")
    if dest.exists():
        return decode_catalog(dest.read_bytes(), pin), 0
    limit = API_LIMIT if max_bytes is None else min(max_bytes, API_LIMIT)
    if not limit:
        raise BudgetExceeded("No budget for catalog")
    with read(reg.rstrip("/") + "/" + pin) as f:
        need(getattr(f, "status", 200) == 200, "Unexpected catalog response")
        if int(getattr(f, "headers", {}).get("Content-Length", 0)) > limit:
            raise BudgetExceeded("Catalog exceeds budget")
        raw = f.read(limit)
        ledger.reserve(len(raw))
    result = decode_catalog(raw, pin)
    atomic(dest, raw)
    return result, ledger.spent


def select(entries, repo, file=None, revision=None, profile="standard"):
    matches = [
        item
        for item in entries
        if item["source"]["repo"] == repo_name(repo)
        and (file is None or item["source"]["file"] == file)
        and item["profile"] == profile
        and (revision is None or item["source"]["revision"] == revision)
    ]
    need(
        matches,
        "No prepared entry. Ask the owner for a compatible registry. Full download refused.",
    )
    need(len(matches) == 1, "Ambiguous model. Specify --file and --revision.")
    return matches[0]


def bind(reg, item, cache, max_bytes=None):
    from .ggtransfer import manifest
    from .delivery import Ledger

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    size = Ledger(max_bytes)
    doc = manifest(reg, cache, item["pin"], size)
    match(doc, item)
    return size.spent


def pull(
    link,
    repo,
    cache,
    *,
    file=None,
    revision=None,
    profile="standard",
    exact=False,
    plan=False,
    max_bytes=None,
):
    from .ggorigin import connection

    reg, _ = connection(link)
    entries, cost = catalog(link, cache, max_bytes)
    item = select(entries, repo, file, revision, profile)
    remaining = lambda: None if max_bytes is None else max_bytes - cost
    initial = cost
    cost += bind(reg, item, cache, remaining())
    result = g.receive(reg, item["pin"], cache, exact, plan=plan, max_bytes=remaining())
    summary = dict(
        source=item["source"],
        pin=item["pin"],
        catalog_bytes=initial,
        manifest_bytes=cost - initial,
    )
    if plan:
        summary.update(
            plan=result,
            metadata_bytes_read=cost,
            total_if_installed_now=cost + result["remaining_payload_bytes"],
        )
    else:
        path, n = result
        summary.update(path=str(path), weight_bytes=n, total_bytes=cost + n)
    return summary


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ["list", "inspect", "prepare", "pull"]:
        p = sub.add_parser(name)
        p.add_argument("repo")
        p.add_argument("--revision")
        if name in ("inspect", "prepare"):
            p.add_argument("file")
        if name == "inspect":
            p.add_argument("--max-prefix", type=int, default=HEADER_LIMIT)
        if name == "prepare":
            p.add_argument("registry", type=Path)
            mode = p.add_mutually_exclusive_group(required=True)
            mode.add_argument(
                "--local-file",
                type=Path,
                help="Use an already downloaded, matching local source",
            )
            mode.add_argument(
                "--max-source-bytes",
                type=int,
                help="Owner reads the entire source once",
            )
            p.add_argument(
                "--sha256", required=True, help="Trusted SHA-256 of the original GGUF"
            )
            p.add_argument("--compact", action="store_true")
        if name == "pull":
            p.add_argument("--file")
            p.add_argument(
                "--profile", choices=["standard", "compact"], default="standard"
            )
            p.add_argument("--exact", action="store_true")
            p.add_argument("--plan", action="store_true")
    for name in ["pull", "browse"]:
        if name == "browse":
            p = sub.add_parser(name)
        p.add_argument("--catalog", required=True)
        p.add_argument(
            "--cache", type=Path, default=Path.home() / ".cache" / "bitloom" / "studio"
        )
        p.add_argument("--max-bytes", type=int)
    for name in ["index", "serve"]:
        p = sub.add_parser(name)
        p.add_argument("registry", type=Path)
        if name == "serve":
            p.add_argument("pin")
            p.add_argument("--port", type=int, default=8787)
    a = parser.parse_args()
    try:
        if a.action == "index":
            print(index(a.registry))
            return
        if a.action == "serve":
            http, link = serve(a.registry, a.pin, a.port)
            print(link, flush=True)
            with http:
                try:
                    http.serve_forever()
                except KeyboardInterrupt:
                    pass
            return
        if a.action == "browse":
            items, spent = catalog(a.catalog, a.cache, a.max_bytes)
            result = dict(entries=items, catalog_bytes=spent)
        elif a.action == "pull":
            result = pull(
                a.catalog,
                a.repo,
                a.cache,
                file=a.file,
                revision=a.revision,
                profile=a.profile,
                exact=a.exact,
                plan=a.plan,
                max_bytes=a.max_bytes,
            )
        else:
            inv = discover(a.repo, a.revision)
            result = inv
            if a.action != "list":
                info = source(inv, a.file)
                if a.action == "inspect":
                    result = inspect(info, a.max_prefix)[0]
                else:
                    need(
                        info["sha256"] == check(a.sha256),
                        "Source pin differs from repository",
                    )
                    result = prepare(
                        info,
                        a.registry,
                        a.max_source_bytes or 0,
                        a.compact,
                        a.local_file,
                    )
                    result["catalog_link"] = index(a.registry)
                result["metadata_bytes"] = inv["metadata_bytes"]
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
