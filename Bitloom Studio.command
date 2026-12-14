#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:/Applications/Ollama.app/Contents/Resources:$PATH"
if ! command -v ollama >/dev/null; then echo 'Install the local Ollama app first.';exit 1;fi
python3 -m venv .venv-studio
.venv-studio/bin/python -m pip install --disable-pip-version-check '.[studio]'
if ! curl -fsS --noproxy '*' http://127.0.0.1:11434/api/version >/dev/null 2>&1; then open -a Ollama;fi
exec .venv-studio/bin/bitloom-studio "$@"
