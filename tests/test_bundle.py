from pathlib import Path
import json, io, tempfile, unittest, contextlib
from unittest.mock import patch
import gguf, numpy as np
from bitloom_cli import Client, hub as h, bundle, studio
from bitloom_cli.client import command


class SetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.reg = self.root / "reg"
        self.repo = "Example/NewModel"
        w = gguf.GGUFWriter(self.root / "Demo-Q8_0.gguf", "llama", split_max_tensors=1)
        self.tensors = {}
        for i in range(3):
            data = np.random.default_rng(i).integers(
                0, 256, size=(2048, 34), dtype=np.uint8
            )
            self.tensors[f"blk.{i}.k"] = data
            w.add_tensor(f"blk.{i}.k", data, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        self.files = {
            p.name: p.read_bytes()
            for p in sorted(self.root.glob("*.gguf"), reverse=True)
        }
        self.assertEqual(len(self.files), 3)
        self.calls = []
        self.rows = [
            dict(file=k, sha256=h.sha(v), size=len(v), excluded="Split GGUF")
            for k, v in self.files.items()
        ]
        self.inv = dict(
            repo=self.repo, revision="a" * 40, files=self.rows, metadata_bytes=314
        )
        self.n = sum(map(len, self.files.values()))

        def read(url, span):
            name = url.rsplit("/", 1)[-1]
            a, b, total = span
            self.calls.append((name, a, b))
            return self.files[name][a:b]

        for p in [
            patch.object(h, "discover", return_value=self.inv),
            patch.object(h, "request", side_effect=read),
        ]:
            p.start()
            self.addCleanup(p.stop)

    def prepare(self):
        return Client.prepare(
            self.repo, self.reg, max_source_bytes=self.n, quant="Q8_0"
        )

    def test_reassembly_and_cli(self):
        (spec,) = Client.variants(self.repo)
        result = self.prepare()
        self.assertEqual(sum(b - a for _, a, b in self.calls), self.n)
        self.assertEqual(result["selection_sha256"], spec["pin"])
        self.calls.clear()
        self.assertEqual(self.prepare()["source_bytes"], 0)
        cache = self.root / "cache"
        c = Client(result["catalog_link"], cache=cache)
        n = c.plan(self.repo)["plan"]["remaining_payload_bytes"]
        with self.assertRaises(ValueError):
            c.pull(self.repo, max_bytes=n - 1)
        model = c.pull(self.repo, max_bytes=n)
        self.assertEqual(n, model.downloaded_bytes)
        self.assertEqual(c.pull(self.repo, max_bytes=0).downloaded_bytes, 0)
        exact = c.pull(self.repo, exact=True)
        r = gguf.GGUFReader(str(exact.path))
        self.assertIsNone(r.get_field("split.count"))
        self.assertEqual(len(r.tensors), 3)
        for t in r.tensors:
            self.assertEqual(t.data.tobytes(), self.tensors[t.name].tobytes())
        with (
            patch.object(studio, "register", return_value="demo"),
            patch.object(
                studio, "chat", return_value=dict(message=dict(content="yes"))
            ),
        ):
            self.assertEqual(exact.ask("test"), "yes")
            dest = io.StringIO()
            with contextlib.redirect_stdout(dest):
                command(
                    [
                        "ask",
                        self.repo,
                        "test",
                        "--exact",
                        "--catalog",
                        c.catalog,
                        "--cache",
                        str(cache),
                    ]
                )
            self.assertEqual(json.loads(dest.getvalue())["answer"], "yes")
        model.path.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "changed"):
            model.ask("test")
        self.assertFalse(self.calls)

    def test_before_weight_reads(self):
        with self.assertRaises(ValueError):
            Client.prepare(self.repo, self.reg, max_source_bytes=self.n - 1)
        with self.assertRaises(ValueError):
            Client.prepare(
                self.repo, self.reg, max_source_bytes=self.n, selection_sha256="b" * 64
            )
        s = bundle.choose(self.inv)
        s["parts"][1]["revision"] = "b" * 40
        s["pin"] = h.sha(h.canonical(s["parts"]))
        with self.assertRaisesRegex(ValueError, "Mixed"):
            bundle.prepare(s, self.reg, self.n)
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "No complete"):
            self.prepare()
        self.assertFalse(self.calls)

    def test_tamper_does_not_commit(self):
        key = next(iter(self.files))
        data = self.files[key]
        self.files[key] = data[:-1] + bytes([data[-1] ^ 1])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.prepare()
        self.assertFalse(list((self.reg / "receipts").glob("*")))
        self.files[key] = data
        self.assertEqual(self.prepare()["source_bytes"], self.n)

    def test_wrong_split_number(self):
        a, b = list(self.files)[:2]
        self.files[a] = self.files[b]
        with self.assertRaisesRegex(ValueError, "shard index"):
            self.prepare()

    def test_interrupted_and_recovered(self):
        real = h.request.side_effect

        def fail(url, span):
            if span[0] > 0:
                raise OSError("link lost")
            return real(url, span)

        h.request.side_effect = fail
        with self.assertRaisesRegex(OSError, "lost"):
            self.prepare()
        self.assertFalse(list((self.reg / "receipts").glob("*")))
        h.request.side_effect = real
        self.assertEqual(self.prepare()["source_bytes"], self.n)

    def test_studio_owner(self):
        app = studio.Studio(self.root / "ui")
        app.discover(self.repo)
        key = app.state["inventory"][0]["key"]
        with self.assertRaises(ValueError):
            app.build_source(key)
        app.estimate_source(key)
        app.build_source(key)
        self.assertIn("#", app.state["owner_link"])
        self.assertEqual(len(app.state["directory"]), 1)

    def test_ambiguous(self):
        self.rows.append(
            dict(file="other-Q8_0.gguf", size=200, sha256="c" * 64, excluded=None)
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            self.prepare()
        self.assertFalse(self.calls)
