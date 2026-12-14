# Bitloom Studio · development 0.11.0rc2

[Use Python, the CLI or Studio and prepare single or split models](USAGE.md). For direct installs see [the public GGUF guide](DIRECT.md). Only the progressive registry workflow requires a prepared link. Looking up a repository alone does not start an installation.

## Receiver on a Mac

Install Python 3.10+ and the local Ollama app. Open Ollama. From the extracted Bitloom-Lab directory run

```bash
bash "Bitloom Studio.command"
```

1. Paste the registry link from the model owner. Use a trusted channel to verify the SHA-256 pin. Studio saves the last successful link and up to twelve recent links in registry.link and recent.json under `~/.cache/bitloom/studio`. Switch sources from **Recent registries**, then check size again. **Forget saved links** removes those links and clears the active conversation while retaining installed files. Opening Studio alone fetches no model data.
2. **Connect and check size** gets the small index if missing. Only the index is fetched. Studio checks the cache and displays the missing payload, request count and local disk estimate. An invalid source stops here. A model page, Ollama tag and ordinary GGUF URL do not provide this index.
3. **Install preview** retrieves the missing base data. This may affect accuracy. After verification, Studio creates an Ollama model from the reconstructed local file and opens chat. Ask a question and press Enter. Inspect the local tag with `ollama list`.
4. If needed, select **Exact upgrade**, choose **Check transfer size** and then **Upgrade to exact**. This requires the verified preview and enough space for a second file. The exact result matches the owner's GGUF byte for byte. It retains any quantization already in that GGUF.
5. On reopening, select a stage and check the size again. A valid cached stage needs zero model bytes. Removing the preview while retaining the verified exact file lets the client regenerate a preview offline from that file.

Studio has no remote full-file download path. A dense model still needs information from every layer before inference. The first transfer contains all bytes outside the supported refinement streams. This build selects by precision stage. It cannot predict which individual weights a question needs. Allow space for a full-size reconstructed GGUF for each stage and any additional Ollama imports. Network reductions do not measure memory savings.

## Manual setup for Linux or macOS

```bash
python3 -m venv .studio
source .studio/bin/activate
python -m pip install '.[studio]'
bitloom-studio
```

Open Ollama first or run `ollama serve` separately. Use `bitloom-studio --no-browser` to print the loopback address. Use `--cache` to isolate users or models. Press Ctrl+C to stop the server. To exercise the transfer and byte checks in a new environment without real weights or an Ollama service, run `python lab/check_required_cli.py` with this environment activated.

## Prepare a model once on the owner's machine

For this manual workflow a publisher needs authorized access to a trusted single GGUF containing Q6_K or Q8_0 tensors for the standard profile. Review model terms before distribution. The following commands assume the manual environment above. Set MODEL to a file you already have. The packer writes a separate directory of content-addressed blobs, which requires about one more model's worth of free space. The receiver does not need the source.

```bash
MODEL="$HOME/Models/my-model.gguf"
REGISTRY="$HOME/bitloom-private"
bitloom-gguf inspect "$MODEL"
PIN="$(bitloom-gguf pack "$MODEL" "$REGISTRY")" || exit 1
printf '%s#%s\n' "$REGISTRY" "$PIN"
bitloom-gguf serve "$REGISTRY" "$PIN"
```

The last command prints a private loopback link. Leave this terminal running. On the same machine, paste the link into Studio using a different cache for a realistic cold transfer. The server exposes only the selected index and its blobs. Other local users could read them. Use a trusted computer. The printed loopback link cannot reach another computer by itself.

For a second machine, use your own trusted private HTTPS origin with the same flat directory layout and support for HTTP Range. Connect using `https://your-private-host/models/name/#` followed by the 64 lowercase hex characters of the pin. A mounted private directory and an absolute path followed by # and the pin work too. No hosted model service is included. Use a separate folder per model when granting access. Keep the original GGUF outside the served folder. The receiver rejects redirects, link credentials and query strings in Studio. An HTTPS server must deliver the bytes unchanged.

An alternative on the owner's machine is `bitloom-studio --file "$MODEL"`. Import the existing file, open **Prepare a progressive copy**, then press **Build private registry**. The displayed path applies to that machine. No external service receives the files automatically.

## Choose a preview profile

Run `bitloom-gguf inspect "$MODEL"` before packing. It reads the local tensor directory and estimates first-stage and upgrade bytes. Manifest overhead and repeated chunks are excluded from that estimate. The receiver calculates the actual remaining payload for its cache after connecting. In local file mode, use **Inspect model before import** to see estimates without starting an inference job.

Standard keeps Q4_K tensors intact. Compact mode moves their lowest bit per code into the upgrade. Compact can cause substantial quality loss. It remains opt-in for research. To try it as an owner, choose a separate registry folder and use the same file and environment as above. A receiver needs a12 or later.

```bash
COMPACT="$HOME/bitloom-compact"
PIN_COMPACT="$(bitloom-gguf pack "$MODEL" "$COMPACT" --compact)" || exit 1
bitloom-gguf serve "$COMPACT" "$PIN_COMPACT" --port 8788
```

In Studio local file mode the experimental option appears after inspecting a Q4_K model and opening the preparation panel. The exact digest identifies the same model in both profiles. Keep the two registry pins distinct. An older client will refuse the new compact layout.

## CLI with a trusted registry directory and pin

```bash
CACHE="$HOME/bitloom-receiver"
bitloom-gguf preview "$REGISTRY" "$PIN" "$CACHE" --plan
bitloom-gguf preview "$REGISTRY" "$PIN" "$CACHE"
bitloom-gguf exact "$REGISTRY" "$PIN" "$CACHE" --plan
bitloom-gguf exact "$REGISTRY" "$PIN" "$CACHE"
```

Use only the first two commands for preview. The remaining two are optional. Studio can also start with `--registry "$REGISTRY" --pin "$PIN" --cache "$CACHE"`.

## Resume, plan and reuse a previous revision

The receiver verifies each finished chunk and checks the whole GGUF before activation. A retry can retain the partial bytes of one interrupted HTTP response. The server must return the expected Content-Range to continue at that offset. If the server ignores a requested suffix, the receiver stops. Correct Range support before retrying. Failed integrity checks stop installation. A corrupt local manifest must be removed from the cache after confirming its correct pin.

```bash
bitloom-gguf preview "$REGISTRY" "$NEW_PIN" "$CACHE" --plan --reuse-pin "$OLD_PIN"
bitloom-gguf preview "$REGISTRY" "$NEW_PIN" "$CACHE" --max-bytes 950000000 --reuse-pin "$OLD_PIN"
bitloom-gguf exact "$REGISTRY" "$NEW_PIN" "$CACHE" --max-bytes 300000000 --reuse-pin "$OLD_PIN"
```

Run with your own pins and limits. The old verified file must exist at the requested stage in the same cache. Omit --reuse-pin if it does not. Matching decoded chunks are copied from that file even if their order changed. Weight changes that touch most chunks can eliminate savings. This mechanism cannot infer that two unrelated model families share useful weights.

The limit covers application response bytes read for one registry operation, including any uncached manifest. It excludes headers, transport overhead and the Ollama import. Each retry or button click has a new limit. Studio also accepts --max-bytes and --reuse-pin with --registry. Studio caps each install at the displayed missing payload. The CLI field remaining_payload_bytes accounts for partial files and duplicate payloads. The older upper bound includes whole interrupted chunks. A budget below the remaining cost blocks weight requests. Use a private cache owned by one user. Mixing concurrent writers from different client versions is unsupported.

## What the codec does

The packer walks the GGUF tensor offsets, preserves the tokenizer, layout, metadata and every byte outside selected blocks, and divides long spans into chunks of at most 8 MiB. In Q6_K, each 210-byte block contains 256 quantized codes. We move two low bits per code into a 64-byte refinement. The 146-byte first stream retains all the high bits, scales and block factors. In Q8_0 each 34-byte block splits into 26 and 8 bytes. The preview fills the missing bits with alternating midpoint rounding. A receiver verifies the manifest and chunk hashes, writes a resumable partial file, checks the completed digest, then renames it. It fetches only the refinement chunks on upgrade, reusing the preview. Preserving native block widths enables ordinary GGUF readers to run both versions. Memory and final disk size are unchanged by this transport split. Cumulative traffic includes the manifest and HTTP overhead. The technique uses ordinary bit-plane decomposition. No novelty claim is made.

## Memory-constrained hosts

If Ollama fails to load a large model, try `bitloom-studio --low-memory` or `bash "Bitloom Studio.command" --low-memory`. This requests memory mapping, a 1,024-token context and a batch size of 32. Normal Studio uses 2,048 context tokens. Either setting permits up to 256 generated tokens. Ollama controls the actual memory mapping behavior.

The development runner also started its separate Linux Ollama server with `LLAMA_ARG_REPACK=0`. When reproducing locally, stop any other Ollama server you own first. Start a single server with `OLLAMA_NO_CLOUD=1 LLAMA_ARG_REPACK=0 ollama serve`. The Studio flag does not restart your server or change its environment. Check Ollama logs to confirm the actual loading mode. Memory requirements vary with the machine, model and installed Ollama version.

## Failure recovery and privacy

- Ollama unreachable — open the app, check `ollama list` and confirm `curl http://127.0.0.1:11434/api/version`. Studio targets the default loopback service. It checks the imported Modelfile digest. A different Ollama format may fail that check.
- Interrupted transfer — repeat the same selection. Partial registry files are verified at chunk boundaries. A broken checksum stops activation. Check disk and source before retrying.
- Low space — check `df -h ~` and `ollama list`. Removing a Studio cache file does not remove its Ollama copy. Keep preview files until the upgrade succeeds. Only remove tags you recognize and no longer need.
- Blank or incoherent replies — check the model template with `ollama show --modelfile NAME`, compare against the exact GGUF and record model/version. The preview is approximate. Studio forwards at most seven recent messages. Ollama can truncate long conversations. Models unload after each response to conserve idle memory.
- Keep the UI on loopback. It uses a per-process request token and origin checks. These do not protect against other users or software on the same machine. Use a trusted machine and trusted model files. No publishing, push or remote chat option is included.

For local testing see CONTRIBUTING.md. Run `python -m unittest discover -s tests -p test_studio.py -v` for the local receiver and UI service tests.
