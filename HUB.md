# Find a model and download it in stages

For public GGUF selection, downloads and upgrades, see [Direct mode](DIRECT.md). The material below covers the earlier workflows.

For automatic preparation including numbered sets, see [Using Bitloom](USAGE.md). The lower-level bitloom-hub inspection commands below work with single GGUF files.

Bitloom accepts a Hugging Face repository name without adding that name to a list in the code. There are two separate questions. Can Bitloom read the source layout? Has someone already prepared and made the required pieces available?

## I want to run a model

Install the Studio extra using the [setup guide](STUDIO.md). Obtain a trusted prepared catalog link. The link contains a local path or registry URL followed by a # and the SHA-256 of the catalog. Confirm that hash with the provider through a trusted channel. Content hashes detect changes but cannot establish who produced a model or whether a model is safe. This distribution contains no weights or hosted catalog.

In Studio, paste the link, choose **Browse catalog**, select the model and profile, and check the selection. Read the transfer estimate before requesting the preview. Try the preview in Ollama, then upgrade only if needed. Keep the cache for reuse. The preview needs the whole model's structure and lower-precision data for all its layers. A prompt does not determine which layers to fetch. The reconstructed GGUF occupies its full file size at both stages. Budget additional space for the cache and Ollama.

Set LINK to your provider's complete quoted catalog link. Here is the CLI equivalent for the example below.

```bash
REPO=bartowski/SmolLM2-360M-Instruct-GGUF
bitloom-hub browse --catalog "$LINK"
bitloom-hub pull "$REPO" --catalog "$LINK" --plan
bitloom-hub pull "$REPO" --catalog "$LINK" --max-bytes 296100000
bitloom-hub pull "$REPO" --catalog "$LINK" --exact --max-bytes 90500000
bitloom-hub pull "$REPO" --catalog "$LINK" --exact --max-bytes 0
```

Use --file and --revision to resolve multiple matches. The default is standard. Explicit --profile compact is experimental. A plan can fetch the catalog and manifest. The per-command limit counts response bodies including uncached metadata. It excludes HTTP and TLS overhead. Set --cache to the same directory each time. A missing entry, ambiguous match or insufficient allowance stops the pull. Bitloom never falls back to downloading the original Hugging Face weights. Normal ollama pull commands run independently.

## I have a repository name

Open the public lookup section in Studio, list the files and inspect a candidate. For a reproducible check, pin the complete revision in the CLI.

```bash
REPO=bartowski/SmolLM2-360M-Instruct-GGUF
FILE=SmolLM2-360M-Instruct-Q8_0.gguf
REV=7be6f65f1db715fe5dc5a4634c0d459b4eed42ec
bitloom-hub list "$REPO" --revision "$REV"
bitloom-hub inspect "$REPO" "$FILE" --revision "$REV"
```

Listing reads repository metadata. Inspection adds a bounded prefix of the GGUF, up to 16 MiB or half the file, whichever is smaller. A prefix can include some initial weight data. A server that ignores or shifts the requested range is rejected before reading its response body. An estimate cannot validate the remaining bytes, preview quality, available memory, or Ollama compatibility.

The public lookup supports anonymous access to eligible single-file GGUFs and complete numbered splits with readable directories. Repositories containing only safetensors, incomplete GGUF sets, gated files, adapters, unknown tensor types or oversized directories may have no usable result. Standard separates refinements for Q8_0 and Q6_K. Compact can additionally split Q4_K. Other supported layouts travel intact. A file needs eligible tensors. The runtime must separately understand the architecture, tokenizer and chat template.

## I am preparing a catalog

Only the preparer reads the entire source. Verify its origin, digest and applicable license first. The command below consumes up to 386,405,280 source bytes plus repository metadata. It streams the source into a local registry and does not publish it. Keep the registry outside your source tree. Use the variables from the inspection example.

```bash
REG="$HOME/bitloom-registry"
SHA=c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b
bitloom-hub prepare "$REPO" "$FILE" "$REG" --revision "$REV" --sha256 "$SHA" --max-source-bytes 386405280
LINK="$(bitloom-hub index "$REG")"
printf '%s\n' "$LINK"
```

To reuse an existing file, replace --max-source-bytes and its argument with --local-file "/path/to/model.gguf". The public repository metadata is still queried. Repeating a verified preparation reuses its receipt. Separate runs of inspect and prepare each read their own prefix. Preparation checks the full source digest before committing a receipt. Indexing checks the referenced data and returns a pinned link. Reindex after adding entries and keep old pins available to existing clients.

For testing on this machine, run the command below in the preparer's terminal and use its printed HTTP link in Studio or another terminal. The server binds to loopback and exposes only the selected catalog, manifests and payloads. Stop with Ctrl+C.

```bash
bitloom-hub serve "$REG" "${LINK##*#}"
```

## Evidence and limits

SmolLM2 360M Instruct Q8_0 ran on Linux CPU with Ollama at both stages. A fresh receiver transferred 296,046,048 bytes including metadata and another 90,439,680 for exact reconstruction. Repeating either stage transferred zero bytes with the cache intact. Upgrading costs 80,448 bytes of metadata above the original size across both steps. The benefit comes from delaying or skipping the refinement. One short response at each stage only tests execution.

Separate prefix checks covered Phi 3.5 Mini, Gemma 2 9B, Llama 3.1 8B, DeepSeek R1 Distill Qwen 14B, Qwen 2.5 Coder 7B and Qwen 2.5 32B in Q4_K_M. These checks establish layout readability only. Preview quality needs independent testing per model. See [model comparisons](MODEL-REPORT.md).
