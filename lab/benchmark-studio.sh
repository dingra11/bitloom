#!/usr/bin/env bash
# A new local development comparison, with no remote download or publishing.
set -eu -o pipefail
cd "$(dirname "$0")/.."
key="${1:?Supply a model key from src/bitloom_cli/catalog.json}"
source_file="${2:?Supply the absolute GGUF path}"
work="${3:?Supply a new absolute scratch path}"
[[ "$work" = /* && "$source_file" = /* && -f "$source_file" ]] || exit 2
[[ "$key" =~ ^[a-zA-Z0-9_.-]+$ && "$key" != .* ]] || exit 2
if [[ -e "$work" ]];then echo 'Choose an unused working directory.';exit 2;fi
python - "$source_file" "$work" "$key" <<'PY'
from pathlib import Path
import sys,shutil,json
from bitloom_cli import studio
from bitloom_cli import ggstage as g
src,root,key=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
doc=json.loads(Path(g.__file__).with_name('catalog.json').read_bytes())[key]
if doc['size']!=src.stat().st_size: raise ValueError('Check file size and key')
if shutil.disk_usage(root.parent).free<doc['size']*4+(64<<20):
    raise OSError('Allow room for a registry and three GGUF files. Check Ollama space separately.')
print('Local Ollama',studio.api('version'))
PY
mkdir -p "$work"
out="$work/$key"
python lab/multi12.py pack "$key" "$source_file" "$work/blobs" "$work/spill" "$out" 0
python lab/multi12.py preview "$work/blobs" "$work/spill" "$out" "$work/preview"
early=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["preview"])' "$out/manifest.json")
original=$(python -c 'import sys,json;print(json.load(open(sys.argv[1]))["exact"])' "$out/manifest.json")
early="$work/preview/$early.gguf"
python lab/probe12.py "$early" "$out" preview
python lab/multi12.py exact "$work/blobs" "$work/spill" "$out" "$work/exact" "$early"
exact="$work/exact/$original.gguf"
python lab/probe12.py "$exact" "$out" exact
python lab/multi12.py control "$exact" "$work/standard.gguf" "$out"
python lab/probe12.py "$work/standard.gguf" "$out" standard
python lab/audit12.py "$out" | tee "$out/audit.json"
