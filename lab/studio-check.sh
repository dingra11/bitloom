#!/usr/bin/env bash
# Offline after installing [studio]. Uses the wheel currently on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."
unset PYTHONPATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m pip check
bitloom-studio --help >/dev/null
bitloom-gguf inspect --help >/dev/null
bitloom-hub --help >/dev/null
bitloom ask --help >/dev/null
bitloom studio --help >/dev/null
for name in direct bundle hub compact recent ggtransfer required_only studio; do
  python -m unittest discover -s tests -p "test_${name}.py" -v
done
python lab/check_required_cli.py
