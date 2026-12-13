import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from bitloom_cli import cli, sfcodec as codec


class ReceiverTests(unittest.TestCase):
    def test_stages(self):
        rows=cli.demo()['stages']
        self.assertEqual(sum(r['delta_bytes'] for r in rows),rows[-1]['full_bytes'])
        self.assertEqual([r['repeat_bytes'] for r in rows],[0,0,0])
        self.assertGreater(rows[0]['rmse'],rows[1]['rmse'])
        self.assertGreater(rows[1]['rmse'],rows[2]['rmse'])

    def test_manifest_pin(self):
        with TemporaryDirectory() as d:
            src,dst=Path(d)/'origin',Path(d)/'cache'
            codec.pack(src,[('x',np.ones((128,128),'f4'))],{},{})
            with codec.local_publisher(src) as url:
                with self.assertRaises(ValueError):
                    codec.fetch(url,dst,3,expected_hash='0'*64)
                self.assertFalse((dst/'base.sf3').exists())
                codec.fetch(url,dst,3,expected_hash=codec.digest(src/codec.INDEX))
                codec.verify(dst,3)

    def test_json_stdout(self):
        import contextlib, json, io
        from unittest.mock import patch
        def noisy():
            print('diagnostic')
            return {'ok':True}
        out, err = io.StringIO(), io.StringIO()
        with patch.object(cli,'dispatch',noisy), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cli.main()
        self.assertEqual(json.loads(out.getvalue()),{'ok':True})
        self.assertIn('diagnostic',err.getvalue())
