"""On-device validation. No hardware serial numbers, private paths or prompt history."""

import argparse, json, sys, platform, subprocess, threading
from tempfile import TemporaryDirectory
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
from importlib.metadata import version
from bitloom_cli import Client, studio
from bitloom_cli.ggstage import digest


def run(p, opts):
    if sys.platform != "darwin" or not platform.mac_ver()[0]:
        p.error("Native macOS required")
    if (
        subprocess.run(
            ["sysctl", "-in", "sysctl.proc_translated"], capture_output=True, text=True
        ).stdout.strip()
        == "1"
    ):
        p.error("Run a native Python installation outside Rosetta")
    if opts.out.exists():
        p.error("Choose an unused output filename")
    result = dict(
        platform=platform.machine(),
        macos=platform.mac_ver()[0],
        python=platform.python_version(),
        bitloom=version("bitloom-cli"),
        ollama=studio.api("version"),
        inference="untested",
    )
    with TemporaryDirectory() as root:
        cache = Path(root)
        http, url = studio.server(studio.Studio(cache))
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            with build_opener(ProxyHandler({})).open(url, timeout=5) as r:
                if b'id="messages"' not in r.read():
                    raise RuntimeError("Studio page missing")
            result["studio_http"] = True
        finally:
            http.shutdown()
            http.server_close()
        if opts.catalog:
            c = Client(opts.catalog, cache=cache)
            left = opts.max_bytes
            for stage in ("preview", "exact"):
                m = c.pull(
                    opts.repo, exact=stage == "exact", max_bytes=left, file=opts.file
                )
                left -= m.downloaded_bytes
                answer = m.ask(
                    "What is the capital of France? Reply with one word.",
                    low_memory=True,
                )
                if not answer.strip() or digest(m.path) != m.sha256:
                    raise RuntimeError("Missing response or wrong model")
                row = json.loads(
                    subprocess.check_output(
                        [
                            "bitloom",
                            "ask",
                            opts.repo,
                            "What is the capital of France? Reply with one word.",
                            "--low-memory",
                            "--cache",
                            str(cache),
                            "--catalog",
                            opts.catalog,
                        ]
                        + (["--exact"] if stage == "exact" else [])
                        + (["--file", opts.file] if opts.file else []),
                        text=True,
                    )
                )
                if (
                    row["sha256"] != m.sha256
                    or row["downloaded_bytes"]
                    or not row["answer"].strip()
                ):
                    raise RuntimeError("CLI mismatch")
                result[stage] = dict(
                    bytes=m.downloaded_bytes,
                    sha256=m.sha256,
                    python_answer=answer,
                    cli_answer=row["answer"],
                    repeat_bytes=0,
                )
            result["inference"] = "executed"
    with opts.out.open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("Saved", opts.out)
    if not opts.catalog:
        print(
            "Setup only. Pass a prepared catalog, repo and budget for real inference."
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog")
    p.add_argument("--repo")
    p.add_argument("--file")
    p.add_argument("--max-bytes", type=int)
    p.add_argument("--out", type=Path, default=Path("Mac-check.json"))
    opts = p.parse_args()
    if any([opts.catalog, opts.repo, opts.file, opts.max_bytes is not None]) and not (
        opts.catalog and opts.repo and opts.max_bytes and opts.max_bytes > 0
    ):
        p.error("Supply --catalog, --repo and a positive --max-bytes together.")
    run(p, opts)
