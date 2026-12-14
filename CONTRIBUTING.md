# Contributing to Bitloom

Build from a clean checkout using Python 3.10 or newer. Keep model weights, caches, private prompts, signed URLs and credentials out of source control.

## Studio tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[studio]'
bash lab/studio-check.sh
```

The script runs offline after installation. It uses loopback servers and generated GGUF blocks. For browser tests install Playwright separately, then run the following with your own Chromium executable. The browser test stubs Ollama so it can check the interface on a machine with no model.

```bash
python lab/studio_registry_check.py /path/to/chromium /tmp/bitloom-browser-results
```

## Testing an additional model

Record the repository revision, license, file size, GGUF quantization and SHA-256. Compare an existing split against a new one with identical prompts, version and inference settings. Record every requested blob, validate the final file hash, measure cold and repeated transfers, and distinguish network use from disk use. Evaluate answer quality independently before recommending a preview.

The development benchmark accepts a pinned catalog ID and a local GGUF. It starts no cloud jobs. It creates three Ollama tags and retains scratch data. Reserve space for up to four additional model copies in scratch and three imports in the local Ollama store. Point it at a fresh output directory. Example for an authorized Mistral file on a machine with Ollama running locally

```bash
bash lab/benchmark-studio.sh mistral-7b "$HOME/Models/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf" "$HOME/bitloom-new-run"
```

The test writes private model data under the scratch directory. Share only reviewed measurements if permitted. Never commit the scratch folder. For an interrupted experiment, inspect existing evidence before resuming any missing part.

## Pull requests

Include the use case, changes, test results, platform, limitations and any compatible older formats. For performance work include baseline measurements on identical inputs. For security concerns contact the maintainer privately. Contributions to the original code use the MIT license.
