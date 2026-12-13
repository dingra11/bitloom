import tempfile
from pathlib import Path
import unittest
import numpy as np
from bitloom_cli.adaptive import pack2
from bitloom_cli.sfcodec import fetch,local_publisher,FILES
from test_codec import restore


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.origin=self.root/'server'
        self.client=self.root/'client'
        rng=np.random.default_rng(19)
        self.weights={str(i):rng.normal(0,.02,(577,512)).astype('f4') for i in range(12)}
        self.weights.update(bias=np.arange(4,dtype='f4'),zero=np.zeros((16,128),'f4'))
        self.stats={str(i):np.geomspace(.01,10,512).astype('f4') for i in range(12)}

    def test_adaptive_stream(self):
        counts,audit=pack2(self.origin,self.weights,{}, {},self.stats,margin=8000)
        self.assertTrue(any(r['early'] for r in audit.values()))
        self.assertTrue(any(not r['early'] for r in audit.values()))
        self.assertTrue(any(r['alpha']>0 for r in audit.values()))
        self.assertLessEqual(counts[3]/counts[8],.4)
        errors=[]
        total=0
        for b in (3,4,8):
            with local_publisher(self.origin) as host:transfer=fetch(host,self.client,b)
            total+=transfer['delta_bytes']
            self.assertEqual(total,counts[b])
            if b>3:self.assertEqual(transfer['added'],[FILES[b]])
            w=restore(self.client,b)
            np.testing.assert_array_equal(w['zero'],self.weights['zero'])
            np.testing.assert_array_equal(w['bias'],self.weights['bias'])
            errors.append(float(sum(np.square(w[k]-v).sum() for k,v in self.weights.items())))
            if b==3:first=w
            if b==4:
                for k,r in audit.items():
                    if r['early']:np.testing.assert_array_equal(w[k],first[k])
        self.assertGreater(errors[0],errors[1])
        self.assertGreater(errors[1],errors[2])
        print('Synthetic only:',counts,'squared errors',errors)

    def test_budget(self):
        with self.assertRaises(ValueError):
            pack2(self.origin,{'a':self.weights['0']},{},{},{},limit=100)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            pack2(self.origin,{'0':self.weights['0']},{},{},{'0':np.full(512,np.nan)})
