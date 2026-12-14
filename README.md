# Bitloom Studio

[Download one published GGUF directly](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/DIRECT.md), verify it and open it in Ollama using Python, the CLI or Studio. Direct upgrades can reuse unchanged tensor ranges.

For the separate progressive workflow, Bitloom delivers a local language model in stages. The model owner prepares a GGUF once. A receiver downloads a preview, runs it in Ollama, then requests the remaining precision only if needed. A completed upgrade matches the original GGUF by SHA-256. Expect the same local file size at both stages.

**Release candidate 0.11.0rc2.** No model weights or hosted registry are included. Use only trusted files and registry links. Model accuracy can drop in preview mode. Read the [comparison and release decision](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/MODEL-REPORT.md) before choosing a profile.

[Use Python, the CLI or Studio and prepare single or split models](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/USAGE.md). For direct installs see [the public GGUF guide](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/DIRECT.md). Only the progressive registry workflow requires a prepared link. Looking up a repository alone does not start an installation.

## Install the prerelease

Python 3.10+ and a running local Ollama server are required for this example.

```bash
python3 -m pip install 'bitloom-cli[studio]==0.11.0rc2'
bitloom studio
```

In Studio, open **Download directly from Hugging Face**, list the files for
`bartowski/SmolLM2-360M-Instruct-GGUF`, and select `Q4_K_M`. Review the publisher
and model terms. This example downloads 270,590,880 weight bytes on a cold cache.
Use the CLI to inspect the selection without fetching any weights.

```bash
bitloom direct bartowski/SmolLM2-360M-Instruct-GGUF --quant Q4_K_M --max-download 280MB --plan
```

[PyPI](https://pypi.org/project/bitloom-cli/) · [GitHub](https://github.com/dingra11/bitloom) · [Project website](https://bitloom-cli.vercel.app/)

## Install from source

Install Python 3.10+ and Ollama. Run these commands from the extracted project on Linux or macOS.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[studio]'
python lab/check_required_cli.py
bitloom-studio
```

The CLI check uses a temporary GGUF fixture. It needs no model download. Studio opens a local browser window. Paste a trusted registry link, inspect the transfer size and choose **Install preview**. Each upgrade needs a fresh size check. Studio can remember and switch between twelve recent sources. Exact-file verification happens before import.

## Use Python with a prepared catalog

Set BITLOOM_CATALOG to the complete trusted catalog link. This example picks the standard preview from an existing catalog.

```python
import os
from bitloom_cli import Client

models = Client(os.environ["BITLOOM_CATALOG"])
repo = "bartowski/SmolLM2-360M-Instruct-GGUF"
print(models.plan(repo))
model = models.pull(repo, max_bytes=300_000_000)
print(model.ask("What is the capital of France?"))
```

Use `bitloom plan`, `bitloom pull` and `bitloom ask` for the same workflow from a terminal. Launch the browser with `bitloom studio`. A model owner can inspect a public repository with `bitloom variants owner/repo` and make a private catalog with `bitloom prepare`. See [examples and limitations](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/USAGE.md).

## Prepare your own private model

```bash
MODEL="$HOME/Models/my-model.gguf"
bitloom-gguf inspect "$MODEL"
PIN="$(bitloom-gguf pack "$MODEL" ./registry)" || exit 1
bitloom-gguf serve ./registry "$PIN"
```

Use the printed link on the same computer. For another machine, see the [private registry instructions](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/STUDIO.md). The default split handles Q6_K and Q8_0 tensors. Experimental compact mode can also split Q4_K. Other tensors travel in full. Block support alone cannot establish model compatibility with Ollama.

## Direct upgrade measurements

| Published pair | New bytes for Q5 | Q5 bytes reused from Q4 | Q5 transfer saved |
|---|---:|---:|---:|
| SmolLM2 360M Instruct | 207,863,552 | 82,080,928 | 28.31% |
| Qwen2.5 1.5B Instruct | 775,897,088 | 349,153,536 | 31.03% |

These Linux CPU trials used the Q4_K_M and Q5_K_M variants in each pinned repository revision. Both finished targets matched the publisher's SHA-256. The percentages apply to the upgrade with Q4 cached. Download Q5 directly if that is the only file you need. No accuracy or speed gain is implied.

## Documentation

- [Installation, command reference and troubleshooting](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/STUDIO.md)
- [Benchmarks, support and known limits](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/MODEL-REPORT.md)
- [Architecture and cache integrity](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/ARCHITECTURE.md)
- [Local test workflow](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/CONTRIBUTING.md)
- [Model and dependency attribution](https://github.com/dingra11/bitloom/blob/v0.11.0rc2/THIRD_PARTY.md)

The initial target is local Ollama inference on Linux and macOS. Native Mac execution still needs verification. No registry fallback, telemetry service, public hosting or automatic quality recommendation is included.
