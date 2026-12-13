# Bitloom

[Research paper (PDF)](https://github.com/dingra11/bitloom/blob/main/Bitloom-Paper.pdf) · [Benchmarks](https://github.com/dingra11/bitloom/tree/main/benchmarks) · [Contributing](https://github.com/dingra11/bitloom/blob/main/CONTRIBUTING.md)

[![PyPI](https://img.shields.io/pypi/v/bitloom-cli?include_prereleases)](https://pypi.org/project/bitloom-cli/)

Progressively download Qwen2.5-1.5B-Instruct weights at three, four and eight bits. Each upgrade reuses the verified cache. The local demo runs on CPU with synthetic weights and requires Python 3.10 or later.

## Install from PyPI

```sh
pip install bitloom-cli
bitloom demo
```

## Python API

```python
from bitloom_cli import demo, sfcodec

print(sfcodec.STAGES)
for record in demo()["stages"]:
    print(record["bits"], record["delta_bytes"], record["repeat_bytes"])
```

See [examples](https://github.com/dingra11/bitloom/tree/main/examples) for a NumPy round trip and a model inference script.

## Local development

```sh
git clone https://github.com/dingra11/bitloom.git
cd bitloom
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests
```

The synthetic demo runs on CPU over loopback. The tests for private files skip by design. See CONTRIBUTING.md and THIRD_PARTY.md. MIT covers original code. Model and data licenses apply separately.

## Model example

The public source runs the uncorrected base and progressive upgrades. The 87.06% result requires the private rank-6 adapter and 16-byte offset. This package excludes those assets and the underlying weights. See benchmarks for aggregate experimental results. The included validation scripts document scoring and audit logic. Exact replay requires the private evidence, frozen profile and original evaluation environment.

Install the model extras. The build reads a pinned Hugging Face snapshot, verifies the checkpoint digest and applies a fixed layer and embedding-row plan. Supply a local snapshot with `--source PATH` to avoid downloading it. Use an empty working area with enough space for the original model, the encoded package and the receiver cache.

```sh
python -m pip install "bitloom-cli[model]"
bitloom build origin > build.json
python -m http.server 8765 --directory origin --bind 127.0.0.1
```

In a second terminal in the same directory, activate the environment and use the hash from the trusted build record. The URL must use HTTPS or local loopback. Use a separate cache for each version.

```sh
. .venv/bin/activate
PIN=$(python -c 'import json; print(json.load(open("build.json"))["manifest_sha256"])')
URL=http://127.0.0.1:8765
bitloom fetch cache "$URL" --manifest-sha256 "$PIN" --bits 3
bitloom verify cache --bits 3
bitloom infer cache "Why do stars twinkle?" --tokens 32
```


## Upgrade without fetching the base again

```sh
bitloom fetch cache "$URL" --manifest-sha256 "$PIN" --bits 4
bitloom verify cache --bits 4
bitloom infer cache "Why do stars twinkle?" --bits 4
bitloom fetch cache "$URL" --manifest-sha256 "$PIN" --bits 8
bitloom verify cache --bits 8
```

The three-bit package already contains a fourth bit for selected matrices and embedding rows. The four-bit upgrade fills in the deferred planes. The eight-bit upgrade appends another four bits. Neither higher tier uses the three-bit adapter. Retaining that adapter in the cache still costs storage. The eight-bit package is the full encoded comparison point. The original floating-point reference is evaluated separately.

| Tier | Serialized package bytes | Additional bytes from prior tier |
|---|---:|---:|
| Mixed three-bit base | 628,914,041 | 628,914,041 |
| Four-bit | 804,647,929 | 175,733,888 |
| Eight-bit | 1,576,634,361 | 771,986,432 |

These sizes come from Phase 8 and include metadata and tokenizer files. A corrected base also needs the exact adapter and any 16-byte offset. The trusted profile is client configuration. Totals exclude the client software, network framing, publisher checkpoint and training data. The four-bit tier exceeds both download limits. The receiver reconstructs dense FP32 parameters and requires substantial CPU RAM and, when CUDA is used, GPU memory. Set SF_CPU=1 for CPU inference. No peak-memory or latency improvement has been established.

