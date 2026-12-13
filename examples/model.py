import json
import subprocess
import sys
from pathlib import Path

from bitloom_cli import sfcodec as codec

cache = Path("cache")
pin = json.loads(Path("build.json").read_text())["manifest_sha256"]
url = "http://127.0.0.1:8765"
codec.fetch(url, cache, 3, expected_hash=pin)
codec.verify(cache, 3)

command = [
    sys.executable, "-m", "bitloom_cli", "infer", str(cache),
    "Why do stars twinkle?", "--bits", "3", "--tokens", "32",
]
result = subprocess.run(command, capture_output=True, text=True, check=True)
print(json.loads(result.stdout)["response"])
