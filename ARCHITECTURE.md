# Bitloom transport

For public GGUF selection, downloads and upgrades, see [Direct mode](DIRECT.md). The material below covers the earlier workflows.

## GGUF transport in Studio 0.11.0a10

The optional gguf reader determines tensor spans once. The publisher now
materializes just this span list before processing large chunks, so the
reader and tokenizer metadata need not live throughout the encoding pass.
The GGUF format on disk is preserved. Only a pinned Bitloom index and blobs
cross the progressive transport. The Ollama service sees a local GGUF.
No model-specific inference kernel is installed in Ollama.

The cache serializes v1 GGUF writers with a Unix file lock. A SHA-256 pin
authorizes the exact metadata bytes. Metadata parsing rejects duplicate keys,
unknown layouts, oversized chunks, non-integral lengths and digest length
conflicts before any weight request. A dry run checks local partial output,
a previous pinned model when supplied, and required preview state. Remaining
costs count worst-case whole chunks. The next response must fit the operation
budget. If only a suffix fits and a server ignores Range, the client declines
the full response before reading its body. A previous file is hashed before
reuse and each copied chunk is checked against the new index. A successful
transfer fsyncs the partial GGUF and atomically renames it after a complete
hash check. The user must still authenticate the pin out of band.

This is an additive receiver change with the same bl-gguf-1 index and
Q6_K / Q8_0 plane layout. No shared library or runtime writes are required.
The separate BLM1 packed CPU backend, quality eligibility checks and signed
index support are independent of the Ollama import path.

## Studio receiver in 0.11.0a11

The receiver opens with a trusted link or an empty source. It never consults
the historical whole-file catalog. The first check reads a limited manifest,
verifies its SHA-256 and scans local state under a cache lock. Each Studio
install must match the active plan's stage, pin and displayed byte count.
The receiver replans under the lock and refuses a larger payload. Each
operation has its own budget. A resumed request requires the correct
Content-Range. The client cannot control bytes buffered by a noncompliant
server or proxy. Reported counts measure application response bodies.

Repeated blob digests are scheduled once. An offset map locates verified
output bytes. Re-splitting an earlier decoded chunk locally recovers the
requested stream even when the same residual belongs to a different base.
Only the needed stream is applied, then each result is checked against its
decoded digest. This avoids retaining another permanent blob cache.
The origin helper binds to loopback with a manifest-specific allowlist.
It is a local test utility. Access control for a private HTTPS service
remains the model owner's responsibility.

## Optional Q4_K preview in 0.11.0a12

A Q4_K block occupies 144 bytes. The first 16 bytes carry the two block factors and packed scale and minimum fields. The other 128 bytes contain 256 four-bit codes, two per byte. The compact profile keeps the block header and three upper bit planes per code. The initial 112 bytes leave 32 bytes for a separate fourth plane. Encoded plane order is one, two, three counting from the least significant bit at zero. Within a plane, take the low nibble's bit then the high nibble's bit, packing four pairs per byte from least to most significant.

The preview estimates the missing bit by choosing the member of each two-code interval nearer the center of the unsigned code range. This is a heuristic. It can change weight magnitudes and degrade generation. The exact upgrade clears both placeholder bits in each packed byte and inserts the verified original bits. Decoding preserves the GGUF block type and any tensor alignment bytes. Q6_K and Q8_0 retain their earlier splits.

The manifest uses a Q4_K layout tag so readers that predate this layout reject it at validation. Standard mode retains the historical layouts and is the default. Preflight inspection reads the local tensor directory and computes payload totals before hashing, deduplication or transfer. A registry plan is authoritative for current cache costs. Profiles are properties of the owner's prepared registry. Changing a local setting cannot make a standard registry supply a compact stream.

Studio saves up to twelve successful registry links in its private cache. Selecting a link requires a new size check. A successful connection clears the active chat and model. The server refuses stale installations when the model pin, stage or number of remaining bytes differs. Forgetting saved links clears local pointers and leaves verified files and Ollama tags in place.
