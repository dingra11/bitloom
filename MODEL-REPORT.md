# Bitloom Studio · model support and release decision

For public GGUF selection, downloads and upgrades, see [Direct mode](DIRECT.md). The material below covers the earlier workflows.

Development snapshot from 14 December 2026. Keep this build private for testing. Standard stays the default. Compact remains optional for controlled experiments. Both exact upgrades passed file integrity checks. A correct upgrade cannot establish the reliability of an earlier preview.

## What someone downloads

Both new tests used single-file Q4_K_M GGUF inputs. These are already quantized models. All numbers below are bytes. Standard is a payload estimate from actual tensor spans before deduplication and indexing. Compact is a measured cold transfer including the manifest over loopback HTTP. The saving compares the compact transfer to downloading the original GGUF once. The last column is the distinct refinement payload needed to reconstruct the original.

| Model | Original GGUF | Standard estimate | Compact measured | Initial saving | Upgrade payload |
|---|---:|---:|---:|---:|---:|
| Mistral 7B Instruct v0.3 | 4,372,812,000 | 4,087,599,328 | 3,324,430,382 | 23.975% | 1,048,576,000 |
| Llama 3.2 3B Instruct | 2,019,377,696 | 1,821,786,656 | 1,519,117,968 | 24.773% | 500,367,360 |

An earlier Qwen2.5 7B Instruct Q3_K_M trial used a different file format mix and five different smoke probes. Its first transfer used 3,672,246,325 of 3,808,391,072 bytes, a 3.57% saving. It has no compact Q4_K result here. Comparing its percentage directly with the new two models would confound model and tensor formats.

Mistral's first upgrade process was killed under memory pressure. The receiver verified 900,552,000 bytes of earlier refinements using the local cached chunks and an incoming blob. It requested the remaining 148,024,000 bytes in 87 responses. The earlier HTTP trace was lost, so the Mistral upgrade figure is a reconstructed payload total. Llama's complete upgrade was recorded directly. Reopening any of the two verified stages for each new model fetched zero bytes. After an upgrade the cumulative logical payload equals the original size plus the manifest in these trials. Disk size and memory do not shrink in proportion to download savings.

## What happened to answers

Each stage answered the same 16 short development prompts with a 16-token generation limit. A match requires exactly the target string after trimming whitespace. The last column counts different responses between compact and exact, regardless of correctness.

| Model | Standard matches | Compact matches | Exact matches | Compact responses changed |
|---|---:|---:|---:|---:|
| Mistral 7B Instruct v0.3 | 10/16 | 4/16 | 9/16 | 12/16 |
| Llama 3.2 3B Instruct | 9/16 | 7/16 | 10/16 | 9/16 |

Mistral compact answered 399 for 17 times 23. Its exact upgrade answered 391. The score also penalizes verbosity. For example, a model that returns 32 followed by an explanation misses a request for just the number. Treat this panel as a check for regressions and interface behavior. It is too small and format-sensitive to measure general accuracy, reasoning ability or perplexity.

## What works and what still needs testing

- The owner needs an authorized local GGUF. A recipient needs a trusted Bitloom registry. Ordinary Ollama tags and direct model URLs cannot supply the separate precision planes. No public model service is bundled.
- The receiver first checks the manifest and local files, reports the missing bytes and requires approval. It refuses an unsupported source. Only missing chunks are requested. The tested GGUF files loaded in Ollama 0.40.22 on Linux CPU. The other catalog entries are reference metadata only.
- The first Mistral load was killed before answering. A subsequent run used memory mapping, smaller batches and disabled repacking. These changed together. The experiment does not isolate a single cause or establish a minimum RAM requirement.
- Each stage requires a full local GGUF. Ollama may also import another copy. Studio's low-memory option reduces the requested context and batch and asks for memory mapping. Model size, architecture, memory layout, server behavior and context still matter.

## Before a stable release

1. On development data, reduce precision loss or narrow supported preview profiles. Compare against ordinary GGUFs at similar download sizes and include tokenizer and index costs. Standard versus compact measures a tradeoff between different byte budgets.
2. Freeze the candidate, quality criteria and baselines before a fresh independent quality study. Measure task performance, perplexity and paired uncertainty. Keep earlier research data retired. The new prompts are development data.
3. Test the full install, upgrade, cancellation, offline reuse and import on real Macs, including memory-constrained Apple Silicon. Track process memory and generation speed separately from transferred bytes.
4. Exercise an authorized HTTPS registry from a second machine. Confirm interruption handling, review model terms and attribution before hosting, and test upgrades from the public package version. Keep the release and data private until separately approved.

