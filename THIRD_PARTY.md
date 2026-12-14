# Attribution and release boundaries

Reviewed on 13 December 2026. The MIT license covers the Bitloom and SpectraFold code. Third-party assets keep their own terms. This source tree excludes the Qwen checkpoint, compressed model weights, dataset text and third-party Python packages.

* **Qwen Team, Qwen2.5-1.5B-Instruct**. [Pinned snapshot](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) and [model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Apache-2.0. SpectraFold changes the matrix encoding through block quantization, row selection and progressive planes. The optional trained Q/V correction adds residuals at inference. These changes are by SpectraFold contributors. Preserve upstream license and notices with any model distribution, identify modifications and review the [license](https://www.apache.org/licenses/LICENSE-2.0). The build copies the upstream license from the snapshot.
* **Allen Institute for AI, AI2 Reasoning Challenge (ARC-Easy)**. [Dataset and terms](https://huggingface.co/datasets/allenai/ai2_arc), CC BY-SA 4.0. See Clark et al., [Think you have Solved Question Answering? Try ARC](https://arxiv.org/abs/1803.05457). We select four-choice questions, change the order of the options and evaluate letter predictions. Distillation uses training prompts. The reports contain derived statistics.
* **Salesforce Research, WikiText-2 raw**. [Dataset and terms](https://huggingface.co/datasets/Salesforce/wikitext), CC BY-SA 3.0. Source material by Wikipedia contributors. See Merity et al., [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). We strip whitespace, select long paragraphs and evaluate truncated token sequences. Distillation uses the training split. No article text is included in the source distribution.

Copies of the license texts are in licenses/. Keep research outputs and adapters private. Review applicable attribution and share-alike obligations for any adaptations before distributing models, adapters or dataset extracts. No implied endorsement or legal clearance. Runtime packages are installed separately. See pyproject.toml for dependencies.

## Studio 0.11.0a9

Studio invokes an independently installed Ollama CLI and loopback HTTP API.
The optional gguf 0.19.0 reader (MIT, Georgi Gerganov and contributors)
provides tensor offsets for the packer. No Ollama executables, gguf sources,
or third-party model weights are redistributed. The catalog links to Qwen
and bartowski files and pins each Hugging Face repository revision and LFS
digest. Review each model card and base model license before use or preparing
a registry, including the Llama 3.1 terms. The private test uses the Qwen
Q3_K_M artifact from Qwen/Qwen2.5-7B-Instruct-GGUF. See STUDIO.md for details.

## Independent evaluation and Studio 0.11.0a10

The new evaluation used the ARC-Easy validation split and WikiText-103 raw training split at the Salesforce dataset link above. See lab/final-data-pins.json for file identities. The test used derived text hashes and loss statistics. No raw final questions or passages are included. The model snapshots were HuggingFaceTB/SmolLM2-135M-Instruct and Qwen/Qwen2.5-0.5B-Instruct. All model data and signed credentials stay outside this archive. The gguf reader and Ollama remain separate installations. Private testing grants no permission to publish upstream assets.

## Local Ollama comparison in 0.11.0a12

The development run used the following third-party GGUF files. Source revision, file name, size and digest are in src/bitloom_cli/catalog.json. These names identify the artifacts used for testing. Weights and model licenses are separate from Bitloom's code license.

- [Mistral-7B-Instruct-v0.3-GGUF](https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF/tree/61fd4167fff3ab01ee1cfe0da183fa27a944db48) and [upstream model](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)
- [Llama-3.2-3B-Instruct-GGUF](https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/tree/5ab33fa94d1d04e903623ae72c95d1696f09f9e8) and [upstream model](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)

No model files, tokenizer files, Ollama binaries or third-party browser binaries are bundled. Before making a model registry available, review the upstream terms and attribution requirements for the particular model and intended users. The development test grants no permission to redistribute any weights. Private measurement logs and generated responses are excluded from this source bundle.
