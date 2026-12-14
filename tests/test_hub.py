from pathlib import Path
import json
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.request import Request
import numpy as np
import gguf
from bitloom_cli import hub as h
from bitloom_cli import ggstage as g
from bitloom_cli.studio import Studio


class Hub(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.reg = self.root / "registry"
        path = self.root / "source.gguf"
        w = gguf.GGUFWriter(path, "llama")
        w.add_string("testing.text", "a real tokenizer can include emojis")
        w.add_array("testing.tokens", ["a", "b"])
        for i, kind in enumerate(("Q4_K", "Q8_0", "Q6_K")):
            t = np.random.default_rng(i).integers(
                0, 256, size=(4096, g.LAYOUT[kind][0]), dtype=np.uint8
            )
            w.add_tensor(
                f"blk.{i}.attn_q.weight",
                t,
                raw_dtype=getattr(gguf.GGMLQuantizationType, kind),
            )
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        self.path = path
        self.data = path.read_bytes()
        self.info = dict(
            repo="NewTeam/Unknown-Model",
            revision="b" * 40,
            file="dir/file name.gguf",
            size=len(self.data),
            sha256=g.sha(self.data),
        )
        self.calls = []

        def read(url, span):
            self.assertIn(
                "/resolve/" + self.info["revision"] + "/dir/file%20name.gguf", url
            )
            a, b, total = span
            self.assertEqual(total, len(self.data))
            self.calls.append((a, b))
            return self.data[a:b]

        p = patch.object(h, "request", side_effect=read)
        p.start()
        self.addCleanup(p.stop)

    def produce(self, compact=False):
        return h.prepare(self.info, self.reg, len(self.data), compact)

    def test_caps_and_independent_local_codec(self):
        with self.assertRaises(ValueError):
            h.prepare(self.info, self.reg, 10)
        self.assertEqual(self.calls, [])
        with self.assertRaisesRegex(ValueError, "budget"):
            h.inspect(self.info, 64)
        for compact in (False, True):
            self.calls.clear()
            receipt = self.produce(compact)
            local = g.pack(self.path, self.root / "reference", compact=compact)
            self.assertEqual(receipt["entry"]["pin"], local)
            self.assertEqual(sum(b - a for a, b in self.calls), len(self.data))
            self.calls.clear()
            self.assertEqual(self.produce(compact)["source_bytes"], 0)
            self.assertEqual(self.calls, [])

    def test_http_receiver_and_zero_repeat(self):
        self.produce()
        self.produce(True)
        _, pin = h.index(self.reg).split("#")
        log = []
        server, link = h.serve(self.reg, pin, record=lambda *r: log.append(r))
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.calls.clear()

        def fetch(**options):
            return h.pull(link, self.info["repo"], self.cache, **options)

        with self.assertRaisesRegex(ValueError, "No prepared"):
            h.pull(link, "Other/Model", self.cache)
        self.assertEqual(len(log), 1)
        plan = fetch(plan=True)
        self.assertEqual(len(log), 2)
        remaining = plan["plan"]["remaining_payload_bytes"]
        with self.assertRaisesRegex(ValueError, "budget"):
            fetch(max_bytes=remaining - 1)
        self.assertEqual(len(log), 2)
        self.assertEqual(fetch(max_bytes=remaining)["total_bytes"], remaining)
        before = len(log)
        self.assertEqual(fetch(max_bytes=0)["total_bytes"], 0)
        self.assertEqual(before, len(log))
        full = fetch(exact=True)
        self.assertEqual(Path(full["path"]).read_bytes(), self.data)
        self.assertEqual(fetch(exact=True, max_bytes=0)["total_bytes"], 0)
        self.assertEqual(
            sum(s for _, _, s in log),
            len(self.data) + plan["manifest_bytes"] + (self.reg / pin).stat().st_size,
        )
        self.assertFalse(self.calls)
        app = Studio(self.cache)
        app.browse(link)
        self.assertEqual(len(app.entries), 2)
        key = next(k for k, v in app.entries.items() if v[1]["profile"] == "standard")
        app.choose_entry(key)
        self.assertEqual(app.state["plan"]["remaining_payload_bytes"], 0)
        self.assertIn(self.info["repo"], app.state["selected_source"])

    def test_wrong_source_never_committed(self):
        self.info["sha256"] = "a" * 64
        with self.assertRaisesRegex(ValueError, "Source digest"):
            self.produce()
        self.assertEqual(list(self.reg.iterdir()), [])

    def test_wrong_catalog_claim_no_weight_requests(self):
        entry = self.produce()["entry"]
        entry["source"]["sha256"] = "c" * 64
        raw = h.canonical(dict(format="bitloom-catalog-v1", entries=[entry]))
        (self.reg / g.sha(raw)).write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "Source digest"):
            h.pull(str(self.reg) + "#" + g.sha(raw), self.info["repo"], self.cache)
        self.assertFalse(list(self.cache.glob("*.gguf")))

    def test_unsupported_shards_and_no_gguf(self):
        doc = dict(
            id=self.info["repo"],
            sha="a" * 40,
            siblings=[
                dict(rfilename="weights.safetensors"),
                dict(rfilename="model-00001-of-00002.gguf"),
                dict(rfilename="mmproj-a.gguf"),
                dict(rfilename="missing.gguf"),
            ],
        )
        with patch.object(
            h, "request", side_effect=lambda url: json.dumps(doc).encode()
        ):
            inv = h.discover(doc["id"])
            self.assertEqual(inv["safetensors_files"], 1)
            for row in inv["files"]:
                with self.assertRaises(ValueError):
                    h.source(inv, row["file"])
            doc["siblings"] = doc["siblings"][:1]
            self.assertEqual(h.discover(doc["id"])["files"], [])

    def test_already_local_and_cached_owner(self):
        result = h.prepare(self.info, self.reg, 0, local=self.path)
        self.assertEqual(result["source_bytes"], 0)
        self.assertEqual(h.prepare(self.info, self.reg, 0)["entry"], result["entry"])
        self.assertFalse(self.calls)
        self.path.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "does not match"):
            h.prepare(self.info, self.root / "other", 0, local=self.path)

    def test_schema_and_network(self):
        for bad in ["a", "a/b/c", "../repo", "a/..", "http://localhost", "repo/x?bad"]:
            with self.assertRaises(ValueError):
                h.discover(bad)
        for bad in (
            "../f.gguf",
            "/f.gguf",
            "x/../f.gguf",
            "model.bin",
            "dir\\name.gguf",
        ):
            with self.assertRaises(ValueError):
                h.filename(bad)
        for bad in (
            "https://evil.invalid",
            "http://hf.co",
            "https://user:pass@hf.co",
            "https://evil-hf.co",
        ):
            with self.assertRaises(ValueError):
                h.Restricted().redirect_request(
                    Request("https://huggingface.co"), None, 302, "", {}, bad
                )
        with self.assertRaises(ValueError):
            h.directory(b"BAD!", 100)
        with self.assertRaises(ValueError):
            h.directory(self.data, 500)
        with self.assertRaises(ValueError):
            h.select(
                [dict(source=self.info, profile="standard")] * 2, self.info["repo"]
            )


class RangeRules(unittest.TestCase):
    def test_refuse_full_response_and_shift_before_body(self):
        for status, content in [
            (200, None),
            (206, "bytes 1-64/10000"),
            (206, "bytes 0-63/10001"),
        ]:
            with (
                self.subTest(status=status, content=content),
                patch.object(h, "build_opener") as factory,
            ):
                response = factory.return_value.open.return_value.__enter__.return_value
                response.headers = {"Content-Range": content}
                response.status = status
                with self.assertRaisesRegex(ValueError, "Range ignored"):
                    h.request("https://huggingface.co/any", (0, 64, 10000))
                response.read.assert_not_called()
