# Contributing to Bitloom

Start with the README demo and run python -m unittest discover -s tests. Work on a branch, keep changes scoped, include a regression test and report your Python version and hardware. Open a pull request at https://github.com/dingra11/bitloom with the test results.

* First issue — test interrupted transfers using a local server and confirm a partial file never replaces a valid cache entry.
* Inference — implement a packed CPU kernel and compare its logits with dense decoding before measuring peak RSS and throughput.
* Evaluation — compare equal-size quantization methods on new questions. Record model revision, sample selection, prompt, byte counts, speed and paired intervals. Keep all rotations of a question together.

Respect contributors, remove secrets and personal information, and keep model weights, private corrections and dataset text out of pull requests. Report security issues privately to the maintainer. Contributions to the original code use the MIT license.
