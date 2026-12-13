import tempfile
import unittest
from pathlib import Path

import numpy as np
from bitloom_cli.correction import factors, offset


class Corrections(unittest.TestCase):
    def test_offset(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'offset.bin'
            np.arange(4, dtype='<f4').tofile(path)
            np.testing.assert_array_equal(offset(path), np.arange(4))
            for raw in [b'x', np.full(4, np.nan, '<f4').tobytes()]:
                path.write_bytes(raw)
                with self.assertRaises(ValueError):
                    offset(path)

    def test_ranks(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'adapter.npz'
            for r in [2, 4, 6]:
                params = {}
                for i in range(28):
                    for p, n in [('q',1536),('v',256)]:
                        k = f'model.layers.{i}.self_attn.{p}_proj'
                        params[k+'.A'] = np.zeros((r,1536), '<f2')
                        params[k+'.B'] = np.zeros((n,r), '<f2')
                np.savez(path, **params)
                self.assertEqual(len(factors(path)),56)
                self.assertLessEqual(628914041 + path.stat().st_size + 16,630653744)
                params[k+'.B'][1,0] = np.inf
                np.savez(path, **params)
                with self.assertRaises(ValueError):
                    factors(path)
