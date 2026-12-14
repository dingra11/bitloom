import contextlib, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import gguf
import numpy as np
from bitloom_cli import Bitloom, direct as d, hub as h, studio, bundle


class DirectTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / "cache"
        self.files = {}
        for i, q in enumerate(("Q4_K_M", "Q5_K_M", "Q6_K")):
            name = f"model-{q}.gguf"
            p = self.root / name
            w = gguf.GGUFWriter(p, "llama")
            w.add_tensor("diff", np.full((512, 512 + i), i, np.float32))
            w.add_tensor("same", np.full((1024, 512), int(i == 2), np.float32))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            self.files[name] = p.read_bytes()
        self.repo = "Test/Model"
        self.inv = dict(
            repo=self.repo,
            revision="a" * 40,
            metadata_bytes=10,
            files=[
                dict(file=k, sha256=h.sha(v), size=len(v), excluded=None)
                for k, v in self.files.items()
            ],
        )
        self.calls = []

        def get(url, span):
            self.calls.append(span)
            a, b, n = span
            raw = self.files[url.rsplit("/", 1)[1]]
            self.assertEqual(n, len(raw))
            return raw[a:b]

        for p in (
            patch.object(h, "discover", return_value=self.inv),
            patch.object(h, "request", get),
        ):
            p.start()
            self.addCleanup(p.stop)

    def fetch(self, q="Q4_K_M", limit="5MB", **kw):
        return Bitloom.load(
            self.repo, quant=q, cache_dir=self.cache, max_download=limit, **kw
        )

    def test_reuse_verified(self):
        m = self.fetch()
        up = self.fetch("Q5_K_M", "2MB", reuse=m)
        self.assertEqual(up.path.read_bytes(), self.files["model-Q5_K_M.gguf"])
        self.assertEqual(up.path.stat().st_size - up.downloaded_bytes, 2 * 2**20)
        self.assertEqual(self.fetch("Q5_K_M", 0).downloaded_bytes, 0)
        self.assertEqual(
            Bitloom.open(up.path, sha256=up.sha256), self.fetch("Q5_K_M", 0)
        )

    def test_speculation_rejected(self):
        m = self.fetch()
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.fetch("Q6_K", reuse=m)
        self.assertFalse(list(self.cache.glob("*.partial")))
        self.assertEqual(len(list(self.cache.glob("*.gguf"))), 1)

    def test_resume(self):
        p = next(iter(self.files.values()))
        self.cache.mkdir()
        (self.cache / (h.sha(p) + ".partial")).write_bytes(p[:901])
        self.assertEqual(self.fetch(limit=len(p) - 901).downloaded_bytes, len(p) - 901)
        self.assertEqual(self.calls[0][0], 901)

    def test_cap(self):
        with self.assertRaises(ValueError):
            self.fetch(limit=1)
        self.assertFalse(self.calls)

    def test_wrong_source(self):
        m = self.fetch()
        self.inv["revision"] = "b" * 40
        with self.assertRaises(ValueError):
            self.fetch("Q5_K_M", reuse=m)

    def test_split(self):
        p = self.root / "Large-Q8_0.gguf"
        w = gguf.GGUFWriter(p, "llama", split_max_tensors=1)
        for i in range(3):
            w.add_tensor("a" + str(i), np.full((64, 64), i, np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        for p in self.root.glob("Large*gguf"):
            self.files[p.name] = raw = p.read_bytes()
            self.inv["files"].append(
                dict(
                    file=p.name, sha256=h.sha(raw), size=len(raw), excluded="Split GGUF"
                )
            )
        m = self.fetch("Q8_0")
        self.assertEqual(len(gguf.GGUFReader(str(m.path)).tensors), 3)
        self.assertEqual(self.fetch("Q8_0", 0).sha256, m.sha256)

    def test_large_offsets(self):
        total = 100586280928
        jobs = list(d.work(0, total, [(2**32 + 17, 2**32 + 2**25, 1)]))
        self.assertEqual(sum(b - a for a, b, _ in jobs), total)
        self.assertTrue(all(b - a <= 16 * 2**20 for a, b, _ in jobs))
        self.assertEqual(jobs[-1][1], total)

    def test_plan(self):
        plan = Bitloom.plan(self.repo, max_download=self.inv["files"][1]["size"])
        self.assertEqual(plan["label"], "Q5_K_M")
        with self.assertRaises(ValueError):
            Bitloom.plan(self.repo, max_download="1GiB", max_ram="1MB")
        with self.assertRaises(ValueError):
            Bitloom.plan(self.repo, max_download="1GiB", selection_sha256="a" * 64)
        self.assertFalse(self.calls)

    def test_cli(self):
        s = io.StringIO()
        with contextlib.redirect_stdout(s):
            d.main([self.repo, "--max-download", "5MB", "--cache-dir", str(self.cache)])
        self.assertEqual(json.loads(s.getvalue())["label"], "Q6_K")

    def test_studio(self):
        app = studio.Studio(self.root)
        app.discover(self.repo)
        key = app.state["inventory"][0]["key"]
        with patch.object(studio, "register", return_value="local"):
            app.mutex.acquire()
            app.work("direct", key + ":0.01:no")
        self.assertEqual(app.state["name"], "local", app.state["status"])

    def test_tampered_cache(self):
        m = self.fetch()
        with m.path.open("r+b") as out:
            out.write(b"FAIL")
        with self.assertRaisesRegex(ValueError, "Damaged cache"):
            self.fetch(limit=0)
        with self.assertRaisesRegex(ValueError, "Offline digest"):
            Bitloom.open(m.path, sha256=m.sha256)
