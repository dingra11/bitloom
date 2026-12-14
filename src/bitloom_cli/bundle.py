"""Publisher-side assembly of a version-pinned GGUF or numbered shard set."""

from pathlib import Path
import hashlib
import json
import re
import shutil
import struct
import tempfile
from types import SimpleNamespace
from . import hub as h, ggstage as g
from .hub import need

SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$", re.I)


def candidates(inv):
    groups = {}
    for row in inv["files"]:
        name = h.filename(row["file"])
        if row["excluded"] not in (None, "Split GGUF") or name.split("/")[
            -1
        ].lower().startswith("mmproj"):
            continue
        match = SPLIT.fullmatch(name)
        stem, index, count = (
            (match.group(1), int(match.group(2)), int(match.group(3)))
            if match
            else (name, 1, 1)
        )
        if not (1 <= index <= count <= 128) or (match and count == 1):
            continue
        group = groups.setdefault((stem, count), {})
        need(index not in group, "Duplicate part number")
        group[index] = row
    result = []
    for (stem, count), rows in groups.items():
        if len(rows) != count:
            continue
        parts = [
            dict(
                repo=inv["repo"],
                revision=inv["revision"],
                file=rows[i]["file"],
                size=rows[i]["size"],
                sha256=rows[i]["sha256"],
            )
            for i in range(1, count + 1)
        ]
        if any(
            type(r["size"]) != int
            or r["size"] < 128
            or not re.fullmatch("[0-9a-f]{64}", r["sha256"] or "")
            for r in parts
        ):
            continue
        name = stem + ".merged.gguf" if count > 1 else stem
        for r in parts:
            h.address(r)
        result.append(
            dict(
                file=name,
                parts=parts,
                size=sum(r["size"] for r in parts),
                pin=h.sha(h.canonical(parts)),
            )
        )
    return result


def choose(inv, file=None, quant=None):
    valid = candidates(inv)
    if file:
        valid = [v for v in valid if file in (v["file"], v["parts"][0]["file"])]
    if quant:
        need(re.fullmatch("[A-Za-z0-9_]+", quant), "Invalid quantization name")
        valid = [
            v
            for v in valid
            if re.search(
                r"(?:^|[._-])" + re.escape(quant) + r"(?:\.merged)?\.gguf$",
                v["file"],
                re.I,
            )
        ]
    need(valid, "No complete GGUF variant for this selection")
    need(len(valid) == 1, "Ambiguous variant. Select --file or --quant explicitly.")
    return valid[0]


def merge(spec, entries):
    """Build one GGUF directory. Keep original tensor data and the first part's metadata."""
    first = entries[0]
    align = first["alignment"]
    records = []
    names = set()
    cursor = 0
    total = sum(len(d["rows"]) for d in entries)
    need(0 < total <= 200000, "Merged tensor count")
    for i, (d, part) in enumerate(zip(entries, spec["parts"], strict=True)):
        m = d["meta"]
        need(
            all(
                type(m.get(k)) is int and m[k] == v
                for k, v in [
                    ("split.count", len(entries)),
                    ("split.no", i),
                    ("split.tensors.count", total),
                ]
            ),
            "Wrong shard index, count or total",
        )
        need(
            (d["version"], d["arch"], d["alignment"])
            == (first["version"], first["arch"], align),
            "Mixed shard architecture or layout",
        )
        for (name, raw), (offset, _, _) in zip(d["tensors"], d["rows"], strict=True):
            need(name not in names, "Duplicate tensor across shards")
            names.add(name)
            records.append(raw + struct.pack("<Q", offset + cursor))
        cursor += part["size"] - d["start"]
        d["padding"] = (-cursor) % align if i + 1 < len(entries) else 0
        cursor += d["padding"]
    prefix = (
        b"GGUF"
        + first["version"]
        + struct.pack("<QQ", total, len(first["fields"]))
        + b"".join(first["fields"])
        + b"".join(records)
    )
    prefix += bytes(-len(prefix) % align)
    size = len(prefix) + cursor
    _, start, rows = h.directory(prefix, size)
    return prefix, size, rows


def headers(spec):
    entries = []
    prefixes = []
    used = 0
    for part in spec["parts"]:
        d = dict(inherit_arch=entries[0]["arch"]) if entries else {}
        _, prefix, _ = h.inspect(part, shard=d)
        used += len(prefix)
        need(used <= 256 * h.MiB, "Shard prefixes exceed the assembly memory limit")
        prefixes.append(prefix)
        entries.append(d)
    header, size, rows = merge(spec, entries)
    return header, size, rows, entries, prefixes


def estimate(spec):
    if len(spec["parts"]) == 1:
        return h.inspect(spec["parts"][0])[0]
    header, size, rows, ds, prefixes = headers(spec)
    profiles = {}
    for profile in ("standard", "compact"):
        spans = h.regions(rows, len(header), size, profile == "compact")
        delta = sum(
            n // g.LAYOUT[k][0] * g.sizes(k, g.LAYOUT[k][0])[1]
            for k, n in spans
            if k != "raw"
        )
        profiles[profile] = dict(
            eligible=delta > 0, base_bytes=size - delta, upgrade_bytes=delta
        )
    return dict(
        source=dict(file=spec["file"], size=size),
        profiles=profiles,
        architecture=ds[0]["arch"],
        tensor_count=len(rows),
        prefix_bytes=sum(map(len, prefixes)),
        shards=len(ds),
    )


class Joined:
    def __init__(self, spec, header, size, entries, prefixes):
        self.spec, self.size, self.header = spec, size, header
        self.entries, self.prefixes = entries, prefixes
        self.pos = 0
        self.buffer = b""
        self.trace = []

    def stat(self):
        return SimpleNamespace(st_size=self.size)

    def open(self, mode):
        need(mode == "rb", "Read only")
        return self

    def __enter__(self):
        self.it = self.blocks()
        return self

    def __exit__(self, *args):
        self.it.close()

    def tell(self):
        return self.pos

    def seek(self, n):
        need(n == 0 and self.pos == 4, "Unexpected seek")
        self.pos = 0

    def blocks(self):
        yield self.header
        for part, d, prefix in zip(
            self.spec["parts"], self.entries, self.prefixes, strict=True
        ):
            digest = hashlib.sha256()
            with h.Input(part, prefix) as stream:
                digest.update(stream.read(d["start"]))
                while stream.tell() < part["size"]:
                    block = stream.read(min(4 * h.MiB, part["size"] - stream.tell()))
                    need(block, "Truncated shard")
                    digest.update(block)
                    yield block
                need(digest.hexdigest() == part["sha256"], "Shard SHA-256 mismatch")
                self.trace.append(stream.trace)
                yield bytes(d["padding"])

    def read(self, n):
        if not self.pos and n == 4:
            self.pos = 4
            return self.header[:4]
        while len(self.buffer) < n:
            b = next(self.it, None)
            if b is None:
                break
            self.buffer += b
        b, self.buffer = self.buffer[:n], self.buffer[n:]
        self.pos += len(b)
        return b


def prepare(spec, registry, max_bytes, *, compact=False):
    root = Path(registry).resolve()
    parts = spec["parts"]
    need(
        type(max_bytes) == int and max_bytes >= 0,
        "Specify the maximum owner source bytes",
    )
    need(
        h.sha(h.canonical(parts)) == spec["pin"]
        and spec["size"] == sum(p["size"] for p in parts),
        "Changed selection",
    )
    first = parts[0]
    for r in parts:
        need(
            (r["repo"], r["revision"]) == (first["repo"], first["revision"]),
            "Mixed repository revisions",
        )
        h.check(r["sha256"])
        h.address(r)
    if len(parts) == 1:
        result = h.prepare(first, root, max_bytes, compact)
    else:
        root.mkdir(parents=True, exist_ok=True)
        expected = candidates(
            dict(
                repo=first["repo"],
                revision=first["revision"],
                files=[dict(p, excluded="Split GGUF") for p in parts],
            )
        )
        need(expected == [spec], "Incomplete or unordered shard set")
        profile = "compact" if compact else "standard"
        marker = root / "receipts" / (spec["pin"] + "-" + profile + ".json")
        if marker.exists():
            entry = json.loads(marker.read_bytes())
            need(
                entry["source"]["file"] == spec["file"]
                and entry["source"]["repo"] == first["repo"]
                and entry["source"]["revision"] == first["revision"]
                and entry["profile"] == profile,
                "Receipt changed",
            )
            h.verify_entry(root, entry)
            result = dict(entry=entry, source_bytes=0, source_ranges=[])
        else:
            need(max_bytes >= spec["size"], "Budget below complete shard set")
            need(
                shutil.disk_usage(root).free >= spec["size"] + 32 * h.MiB,
                "Not enough disk space for assembly",
            )
            header, size, rows, entries, prefixes = headers(spec)
            need(
                not compact or any(r[1] == "Q4_K" for r in rows),
                "Use standard for a file without Q4_K",
            )
            stream = Joined(spec, header, size, entries, prefixes)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                temp = Path(tmp)
                pin = g.pack(
                    stream, temp, regions=h.regions(rows, len(header), size, compact)
                )
                need(len(stream.trace) == len(parts), "Unverified input")
                manifest = json.loads((temp / pin).read_bytes())
                info = dict(
                    first, file=spec["file"], size=size, sha256=manifest["exact"]
                )
                entry = dict(source=info, profile=profile, pin=pin)
                h.verify_entry(temp, entry)
                for path in temp.iterdir():
                    path.replace(root / path.name)
                h.atomic(
                    root / "provenance" / (spec["pin"] + ".json"), h.canonical(spec)
                )
                h.atomic(marker, h.canonical(entry))
            result = dict(
                entry=entry, source_bytes=spec["size"], source_ranges=stream.trace
            )
    return dict(result, catalog_link=h.index(root), selection_sha256=spec["pin"])


def auto(
    repo,
    registry,
    *,
    max_source_bytes,
    revision=None,
    file=None,
    quant=None,
    selection_sha256=None,
    compact=False,
):
    inv = h.discover(repo, revision)
    spec = choose(inv, file, quant)
    if selection_sha256:
        need(h.check(selection_sha256) == spec["pin"], "Source selection changed")
    return dict(
        prepare(spec, registry, max_source_bytes, compact=compact),
        metadata_bytes=inv["metadata_bytes"],
    )
