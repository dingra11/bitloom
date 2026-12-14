# Using Bitloom

For public GGUF selection, downloads and upgrades, see [Direct mode](DIRECT.md). The material below covers the earlier workflows.

Install the Studio extra from this source tree in a fresh Python 3.10+ virtual environment. These instructions apply to the included code. An older package installed from PyPI may lack these commands. For local inference, open Ollama on this machine. No hosted API key is used.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[studio]'
bitloom --help
```

## Receiver

Request a pinned Bitloom catalog from someone you trust. Check its SHA-256 separately. The catalog can refer to a local directory, loopback HTTP or a private HTTPS origin. Set BITLOOM_CATALOG to the full quoted link including its hash. Use the actual repository name listed in that catalog. This project does not operate a public weight server.

### Python

```python
from bitloom_cli import Client
import os

client = Client(os.environ["BITLOOM_CATALOG"])
repo = "bartowski/SmolLM2-360M-Instruct-GGUF"
plan = client.plan(repo)
print(plan["plan"]["remaining_payload_bytes"])
preview = client.pull(repo, max_bytes=300_000_000)
print(preview.path, preview.downloaded_bytes)
print(preview.ask("What is the capital of France?", low_memory=True))
# Optional upgrade from this same cache
exact = client.pull(repo, exact=True, max_bytes=95_000_000)
print(exact.sha256, exact.downloaded_bytes)
print(exact.ask("What is the capital of France?"))
```

The example budgets are for this one variant. Set your own limits for other models. Use client.models() to see entries. Pass file, revision or profile to plan and pull to resolve ambiguity. An exact pull requires a verified preview unless exact is cached. Model.ask is a single-turn local call. Studio keeps a conversation. The older Bitloom.from_pretrained route is a separate experimental Transformers workflow that can download full weights.

### Command line

```bash
REPO=bartowski/SmolLM2-360M-Instruct-GGUF
bitloom plan "$REPO" --catalog "$BITLOOM_CATALOG"
bitloom pull "$REPO" --catalog "$BITLOOM_CATALOG" --max-bytes 300000000
bitloom ask "$REPO" "What is the capital of France?" --catalog "$BITLOOM_CATALOG"
bitloom pull "$REPO" --catalog "$BITLOOM_CATALOG" --exact --max-bytes 95000000
bitloom ask "$REPO" "What is the capital of France?" --catalog "$BITLOOM_CATALOG" --exact
```

Ask defaults to a zero-byte catalog transfer budget. Pull and plan count uncached metadata and model response bodies per operation. Without --max-bytes, pull can retrieve its whole selected stage. There is no fallback to the full public source. A preview still needs all model layers and occupies a full-size GGUF on disk. Keep space for both stages and any extra Ollama copies. The savings concern network traffic. Preview accuracy varies.

### Interface

Run `bitloom studio`. Paste the catalog link, browse, select a model, check the byte estimate, install the preview and chat. To upgrade, select Exact and check its size first. The server binds to loopback. Keep the terminal open and press Ctrl+C to stop. See [Studio](STUDIO.md) for setup.

## Model owner

Only use sources you trust and have permission to process. Preparing a catalog consumes the complete selected variant on this computer. Public lookup sends the repository ID to Hugging Face and does not require credentials. Review the selected file sizes, repository commit and digests first. The pin detects changes to that selection. An automatically obtained hash alone does not authenticate an author.

```bash
REPO=bartowski/SmolLM2-360M-Instruct-GGUF
REG="$HOME/bitloom-registry"
bitloom variants "$REPO"
bitloom prepare "$REPO" --quant Q8_0 --registry "$REG" --max-source-bytes 386405280
export BITLOOM_CATALOG="$(bitloom-hub index "$REG")"
```

Use --revision with a full commit ID and --selection-sha256 with the variant pin for reproducible selection. Choose --file if there are multiple matching variants. For a split set, specify the first shard or the generated .merged.gguf name. In Studio open **Find or prepare a Hugging Face model**, inspect a selection, then use **Model owner setup** to confirm the full read. This prepares standard mode. Compact is experimental and opt-in from the terminal or Python.

```python
from bitloom_cli import Client

repo = "bartowski/SmolLM2-360M-Instruct-GGUF"
choices = Client.variants(repo)
selected, = [v for v in choices if v["file"].endswith("-Q8_0.gguf")]
receipt = Client.prepare(repo, "./registry",
    file=selected["file"], revision=selected["parts"][0]["revision"],
    selection_sha256=selected["pin"], max_source_bytes=386_405_280)
print(receipt["catalog_link"])
```

Once prepared, the receiver uses the same catalog protocol for either a single file or a merged model. A repeated verified preparation reuses its local receipt. Public metadata is queried again. See [registry setup](HUB.md) for local serving.

## Compatibility and recovery

Bitloom groups complete -00001-of-00002.gguf style sets from one repository revision. It checks shard count, indices, tensor counts, duplicate names, alignment, header bounds and per-file hashes. It constructs a single GGUF with the first shard's metadata, new offsets and the original tensor bytes. Exact mode restores this merged file. To reproduce the original separate containers, retain those files independently. A failed owner read never adds a partial selection to the catalog. Retry preparation with the same pinned inputs. Owner retries may reread source bytes. Receiver retries reuse verified chunks.

Limits include 128 files per set, 16 MiB per directory and merged header, 256 MiB aggregate prefix budget, and an 8 MiB manifest. Inspection can fail on very small files because prefix reads stop at half the file. Some GGUF layouts have no refinement data. The standard profile needs Q8_0 or Q6_K. Compact additionally splits Q4_K and can degrade answers. No universal support for safetensors repositories, gated models, adapters, projectors, arbitrary multimodal packages or unsupported Ollama architectures is implied.

## Mac validation

Run `bash "Validate Mac.command"` on macOS with Ollama installed to exercise a clean temporary installation, tests, CLI, local Studio HTTP and Ollama connection. For an inference check with the example catalog, run the following **instead**.

```bash
bash "Validate Mac.command" --catalog "$BITLOOM_CATALOG" --repo bartowski/SmolLM2-360M-Instruct-GGUF --max-bytes 387000000 --out Mac-inference.json
```

It creates a fresh cache and imports both stages into local Ollama. Imported models remain in Ollama. The JSON records OS and runtime versions, digests, transfers and responses. An HTTP check does not verify Safari rendering. Test chat and upgrade in a browser separately. Linux does not qualify as a Mac pass.
