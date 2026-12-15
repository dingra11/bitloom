"""Offline tests. No Hugging Face, PyTorch or external servers are required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from bitloom_cli.sfcodec import (FILES, STAGES, Quiet, encode_codes, decode_codes,
                     fetch, local_publisher, pack, sizes, unpack, verify)


def restore(path,bits):
    weights={}
    for name,shape,start,x in unpack(path,bits):
        if start is None:
            weights[name]=x
        else:
            if name not in weights:
                weights[name]=np.empty(shape,dtype="f4")
            weights[name][start:start+len(x)]=x
    return weights


class PrefixTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder=Path(tmp.name)
        self.client=self.folder/"client"
        self.pub=self.folder/"server"

    def make(self, group=64):
        rng=np.random.default_rng(2026)
        # Odd row count also exercises a final short chunk.
        data={"matrix":rng.normal(0,.02,(555,256)).astype("f4"),
              "bias":rng.normal(size=555).astype("f4"),"zeros":np.zeros((2,256),"f4")}
        pack(self.pub,data.items(),{"config.json":b"{}"},{"type":"test"},group=group)
        return data

    def test_every_byte(self):
        a=np.arange(256,dtype="u1")
        parts=encode_codes(a)
        self.assertEqual(list(map(len,parts)),[96,32,128])
        for n,bits in enumerate(STAGES,1):
            np.testing.assert_array_equal(decode_codes(parts[:n],256),a>>(8-bits))

    def test_monotone_weight_error_on_fixture(self):
        d=self.make()
        err=[]
        for bits in STAGES:
            out=restore(self.pub,bits)
            np.testing.assert_array_equal(out["bias"],d["bias"])
            np.testing.assert_array_equal(out["zeros"],d["zeros"])
            err.append(float(np.mean((out["matrix"]-d["matrix"])**2)))
        self.assertGreater(err[0],err[1])
        self.assertGreater(err[1],err[2])

    def test_128_and_size_accounting(self):
        self.make(128)
        stats=sizes(self.pub)
        self.assertEqual(stats[8],sum(p.stat().st_size for p in self.pub.iterdir()))
        self.assertEqual(restore(self.pub,4)["matrix"].shape,(555,256))

    def test_incremental_http_without_retransmission(self):
        self.make()
        cumulative=0
        for bits in STAGES:
            with local_publisher(self.pub) as host:
                rec=fetch(host,self.client,bits)
                again=fetch(host,self.client,bits)
            self.assertEqual(again["delta_bytes"],0)
            cumulative+=rec["delta_bytes"]
            self.assertEqual(cumulative,rec["required_bytes"])
            if bits>3:
                self.assertEqual(rec["added"],[FILES[bits]])
            self.assertTrue(np.isfinite(restore(self.client,bits)["matrix"]).all())
        self.assertEqual(cumulative,sizes(self.pub)[8])

    def test_interrupted_upgrade_preserves_cache_and_retries(self):
        self.make()
        upgrade = "/" + FILES[4]
        requests = []

        class InterruptOnce(Quiet):
            def copyfile(self, source, outputfile):
                requests.append(self.path)
                if self.path == upgrade and requests.count(upgrade) == 1:
                    # The server has already advertised the full Content-Length.
                    data = source.read()
                    outputfile.write(data[:len(data) // 2])
                    self.close_connection = True
                    return
                super().copyfile(source, outputfile)

        def snapshot():
            return {p.name: p.read_bytes() for p in self.client.iterdir()}

        with (
            patch("bitloom_cli.sfcodec.Quiet", InterruptOnce),
            local_publisher(self.pub) as host,
        ):
            fetch(host, self.client, 3)
            before = snapshot()
            requests.clear()

            with self.assertRaises(ValueError):
                fetch(host, self.client, 4)
            self.assertEqual(requests, [upgrade])
            self.assertEqual(snapshot(), before)
            verify(self.client, 3)

            retry = fetch(host, self.client, 4)
            self.assertEqual(requests, [upgrade, upgrade])
            self.assertEqual(retry["added"], [FILES[4]])
            verify(self.client, 4)

            requests.clear()
            self.assertEqual(fetch(host, self.client, 4)["delta_bytes"], 0)
            self.assertEqual(requests, [])

    def test_damaged_upgrade_leaves_lower_tier_usable(self):
        self.make()
        with local_publisher(self.pub) as host:
            fetch(host,self.client,4)
            f=self.client/FILES[4]
            f.write_bytes(b"truncated")
            verify(self.client,3)
            with self.assertRaises(ValueError):
                restore(self.client,4)
            self.assertEqual(fetch(host,self.client,4)["added"],[FILES[4]])
        verify(self.client,4)
        with self.assertRaises(ValueError):
            verify(self.client,8)

    def test_equal_length_corruption(self):
        self.make()
        f=self.pub/FILES[3]
        buf=bytearray(f.read_bytes())
        buf[-1]^=1
        f.write_bytes(buf)
        with self.assertRaises(ValueError):
            verify(self.pub,3)

    def test_invalid_tensor(self):
        for n,x in enumerate([np.zeros((3,7)),np.full((3,64),np.nan)]):
            with self.assertRaises(ValueError):
                pack(self.folder/str(n),[("bad",x)],{},{})


if __name__=="__main__":
    unittest.main()
