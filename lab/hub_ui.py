"""Chromium catalog navigation and opt-in transfer. Public discovery and Ollama use fixtures."""

from pathlib import Path
import json
import sys
import tempfile
import threading
from unittest.mock import patch
from playwright.sync_api import sync_playwright
from bitloom_cli import studio, hub, ggstage as g
from studio_registry_check import fixture, ui


def check(chromium, out):
    with (
        tempfile.TemporaryDirectory() as tmp,
        sync_playwright() as pw,
        patch.object(studio, "api", return_value={}),
        patch.object(
            studio, "register", side_effect=lambda p: "bitloom-" + g.digest(p)[:20]
        ),
    ):
        root = Path(tmp)
        model = root / "fixture.gguf"
        fixture(model)
        info = dict(
            repo="Example/Outside-Old-Catalog",
            revision="a" * 40,
            file="model.gguf",
            size=model.stat().st_size,
            sha256=g.digest(model),
        )
        reg = root / "reg"
        for flag in (False, True):
            hub.prepare(info, reg, 0, compact=flag, local=model)
        _, pin = hub.index(reg).split("#")
        requests = []
        http, link = hub.serve(reg, pin, record=lambda *r: requests.append(r))
        threading.Thread(target=http.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(executable_path=chromium)
        try:
            app = studio.Studio(root / "cache")
            with ui(app, browser) as p:
                row = dict(
                    file=info["file"],
                    size=info["size"],
                    sha256=info["sha256"],
                    excluded=None,
                )
                inv = dict(
                    repo=info["repo"],
                    revision=info["revision"],
                    metadata_bytes=123,
                    files=[row],
                )
                with (
                    patch.object(hub, "discover", return_value=inv),
                    patch.object(
                        hub,
                        "request",
                        side_effect=lambda url, span: model.read_bytes()[
                            span[0] : span[1]
                        ],
                    ),
                ):
                    p.click("#lookup summary")
                    p.fill("#publicRepo", info["repo"])
                    p.click("#discover")
                    p.locator("#sourceChoice option").first.wait_for(
                        state="attached", timeout=5000
                    )
                    p.click("#estimateSource")
                    p.locator("#remoteEstimate", has_text="Source estimates").wait_for(
                        timeout=6000
                    )
                    assert not requests
                    p.click("#lookup summary")
                p.fill("#link", link)
                p.click("#browse")
                p.locator("#entry option").nth(1).wait_for(state="attached")
                assert len(requests) == 1
                key = next(
                    k for k, v in app.entries.items() if v[1]["profile"] == "standard"
                )
                p.select_option("#entry", value=key)
                p.click("#chooseEntry")
                p.locator("#estimate:not(:empty)").wait_for()
                assert len(requests) == 2 and app.state["plan"]["profile"] == "standard"
                assert "Outside-Old-Catalog" in p.locator("#modelName").inner_text()
                for w in (390, 1280):
                    p.set_viewport_size(dict(width=w, height=940))
                    assert p.evaluate("document.body.scrollWidth<=window.innerWidth")
                p.click("#load")
                p.locator("#active", has_text="Preview").wait_for()
                assert app.state["spent"] == sum(r[2] for r in requests[2:])
                print("Catalog, manifest, approved preview and both layouts passed")
                out.write_text(
                    json.dumps(
                        dict(
                            backend="Public repository and Ollama stubs, live loopback registry",
                            widths=[390, 1280],
                            catalogs=1,
                            models=2,
                            requests=requests,
                            script=g.digest(__file__),
                        ),
                        indent=2,
                    )
                )
        finally:
            http.shutdown()
            http.server_close()
            browser.close()


if __name__ == "__main__":
    check(str(Path(sys.argv[1]).resolve()), Path(sys.argv[2]))
