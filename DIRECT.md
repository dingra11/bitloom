# Direct downloads from the Hugging Face Hub

Use an existing public GGUF repository. No preparation, hosted Bitloom registry or login is required for this path. A cold install downloads one full chosen export. To defer parts of a single export you still need a prepared catalog. Ordinary byte ranges cannot turn a floating-point checkpoint into an arbitrary low-bit model.

## Install

Use Python 3.10 or later on Linux or macOS with Ollama installed and running locally. The candidate was developed on Linux CPU. Native Mac validation is pending. From a trusted extracted source folder run the following.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[studio]'
bitloom studio
```

## Python

```python
from bitloom_cli import Bitloom

repo = "bartowski/SmolLM2-360M-Instruct-GGUF"
rev = "7be6f65f1db715fe5dc5a4634c0d459b4eed42ec"
plan = Bitloom.plan(repo, revision=rev, quant="Q4_K_M", max_download="280MB")
print(plan["variant"]["file"], plan["source_bytes"], plan["variant"]["pin"])
# Verify publisher, file identity and model terms before installing.
model = Bitloom.load(repo, revision=rev, quant="Q4_K_M",
                     selection_sha256=plan["variant"]["pin"], max_download="280MB")
print(model.path, model.sha256, model.downloaded_bytes)
print(model.generate("What is the capital of France? Reply with one word."))
offline = Bitloom.open(model.path, sha256=model.sha256)
print(offline.ask("Give one example of diffraction."))
```

The offline constructor verifies the file without querying the Hub. Prompt generation uses your running local Ollama. Keep the first file if you want to upgrade.

```python
higher = Bitloom.load(repo, revision=rev, quant="Q5_K_M",
                      max_download="300MB", reuse=model)
print(higher.path, higher.downloaded_bytes)
```

A reuse attempt matches tensor descriptors within two single files in one cache, repository and revision. Equal shapes cannot prove equal weights. Bitloom verifies the finished destination against the published SHA-256. On mismatch it discards the partial file. Retry without reuse only if you accept the additional transfer. Direct upgrades create a separate file. Split upgrades use whole verified parts and do not support this matching algorithm.

## CLI

```bash
REPO=bartowski/SmolLM2-360M-Instruct-GGUF
REV=7be6f65f1db715fe5dc5a4634c0d459b4eed42ec
bitloom direct "$REPO" --revision "$REV" --max-download 280MB --plan
bitloom direct "$REPO" --revision "$REV" --max-download 280MB --quant Q4_K_M --prompt 'Explain gravity in one sentence.'
bitloom direct "$REPO" --revision "$REV" --max-download 0 --quant Q4_K_M
```

Add --reuse followed by the prior direct GGUF path for a single-file upgrade. Use --cache-dir for an alternate location. Use --selection-sha256 to pin the ordered selection from the plan. When no explicit --file or --quant is supplied, the planner uses a fixed nominal label order, a default floor of four bits and the cold budget. It also compares the source size with --max-ram or 70% of detected physical RAM if available. Use --no-auto to require an unambiguous file. Explicit selections override ranking and the floor. Explicit RAM and disk planning ceilings still apply. Use --min-bits to change the automatic floor. The estimator cannot predict accuracy or actual peak memory.

## Studio

Open Download directly from Hugging Face. Enter the repository above, list files and choose Q4_K_M. Enter 0.28 decimal GB, then select Download and open. The size selector uses nominal labels and a decimal budget only. Check local resources separately. For Q5_K_M, select the new file, allow 0.30 GB and check the reuse box. The alternative registry panel handles privately prepared catalogs.

## Scale, failures and cost

```bash
bitloom direct bartowski/Mistral-Large-Instruct-2407-GGUF \
  --revision 948e70cf583002c3b3218d88be46fcb960b7d661 \
  --quant Q6_K --max-download 101GB --max-ram 160GB --max-disk 205GB --plan
```

This example fetches metadata only. The three parts total 100,586,280,928 bytes. The stated resource limits are inputs. No full 100 GB transfer, inference or quality result has been established. The selected file and temporary shards need space on the cache volume. The runtime may make a separate copy. Disk and network effects do not establish RAM savings.

The default cache is ~/.cache/bitloom/studio/direct. Keep it private. Resume by running the same pinned command. A contiguous .partial prefix is retained after network interruption. A mismatched final hash forces a new attempt. The budget covers successful model response bodies during one call, excluding metadata, network framing and previous failed attempts. In-flight requests may be lost. Model hashes attest to consistency with the selected source. Verify publisher identity separately.

Up to 128 numbered files per set, 16 MiB per GGUF directory and merged header, and an 8 MiB listing limit apply. Unsupported architectures, tokenizers, adapters, remote code, custom formats, private repositories and missing HTTP partial responses may prevent installation or inference. Use a trusted, compatible model. No weights are included.
