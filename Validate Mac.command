#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:/Applications/Ollama.app/Contents/Resources:$PATH"
if [[ "$(uname -s)" != Darwin ]];then echo 'Native macOS required. No validation was recorded.';exit 2;fi
if ! python3 -c 'import sys;sys.exit(sys.version_info < (3,10))';then echo 'Install Python 3.10 or newer.';exit 2;fi
if ! command -v ollama >/dev/null;then echo 'Install and open Ollama first.';exit 2;fi
target="$(mktemp -d)"
trap 'rm -rf "$target"' EXIT
python3 -m venv "$target/venv"
export PATH="$target/venv/bin:$PATH" PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH
wheel=dist/bitloom_cli-0.11.0rc2-py3-none-any.whl
if [[ -f SHA256SUMS ]];then
  grep -F "  $wheel" SHA256SUMS | shasum -a 256 -c -
  python -m pip install "${wheel}[studio]"
else
  python -m pip install '.[studio]'
fi
bash lab/studio-check.sh
if ! curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version >/dev/null;then
  open -a Ollama
  for n in {1..30};do curl --noproxy '*' -fsS http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break;sleep 1;done
fi
python lab/mac_check.py "$@"
