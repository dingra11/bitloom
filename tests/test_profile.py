from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import unittest

from bitloom_cli import sfcodec as codec, adaptive


class ProfileTests(unittest.TestCase):
    def test_repair_and_upgrade(self):
        with TemporaryDirectory() as tmp:
            origin, cache = Path(tmp)/'src', Path(tmp)/'dst'
            x=np.random.default_rng(3).normal(size=(1100,512)).astype('f4')
            mask=np.arange(len(x))%100==0
            counts,_=adaptive.pack2(origin,{'x':x},{},{},{},locked={'x':(False,0)},masks={'x':mask})
            meta={'base_sha256':codec.digest(origin/'base.sf3'),'corrections':{}}
            for name,size in [('adapter.npz',100),('offset.bin',16)]:
                (origin/name).write_bytes(b'0'*size)
                meta['corrections'][name]=dict(bytes=size,sha256=codec.digest(origin/name))
            pin=codec.digest(origin/'manifest.json')
            with codec.local_publisher(origin) as url:
                first=codec.fetch(url,cache,3,pin,meta)
                self.assertEqual(first['delta_bytes'],counts[3]+116)
                self.assertEqual(first['required_bytes'],first['delta_bytes'])
                self.assertEqual(codec.fetch(url,cache,3,pin,meta)['delta_bytes'],0)
                codec.verify_profile(cache,meta)
                (cache/'adapter.npz').write_bytes(b'1'*100)
                with self.assertRaises(ValueError):
                    codec.verify_profile(cache,meta)
                self.assertEqual(codec.fetch(url,cache,3,pin,meta)['delta_bytes'],100)
                codec.verify_profile(cache,meta)
                low=np.concatenate([a for _,_,_,a in codec.unpack(cache,3)])
                self.assertEqual(codec.fetch(url,cache,4,pin)['added'],['plus1.sf4'])
                high=np.concatenate([a for _,_,_,a in codec.unpack(cache,4)])
                np.testing.assert_array_equal(high[mask],low[mask])
                self.assertLess(np.mean((x-high)**2),np.mean((x-low)**2))
                with self.assertRaises(ValueError):
                    codec.fetch(url,cache,8,pin,meta)
                self.assertEqual(codec.fetch(url,cache,8,pin)['added'],['plus4.sf8'])
                self.assertEqual(sum(f.stat().st_size for f in cache.iterdir()),counts[8]+116)

    def test_reject_names(self):
        for name in ['../bad','/bad','manifest.json','offset.bin']:
            with self.assertRaises(ValueError):
                codec.sidecars({'corrections':{name:{}}})
