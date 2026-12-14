import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen,Request

from bitloom_cli import ggstage as g
from bitloom_cli import studio as s


class GGUFTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root/'model.gguf'
        self.reg = self.root/'registry'
        self.out = self.root/'out'
        self.data = b'GGUF'+os.urandom(210*1024+34*512)+b'END'
        self.source.write_bytes(self.data)
        self.regions = [('raw',4),('Q6_K',210*1024),('Q8_0',34*512),('raw',3)]
        self.pin = g.pack(self.source,self.reg,self.regions)

    def test_exact_and_bytes(self):
        with self.assertRaises(ValueError):
            g.receive(self.reg,self.pin,self.out,True)
        early,a = g.receive(self.reg,self.pin,self.out)
        self.assertNotEqual(early.read_bytes(),self.data)
        meta = json.loads((self.reg/self.pin).read_text())
        for row in meta['chunks']:
            (self.reg/row[2]).unlink()
        exact,b = g.receive(self.reg,self.pin,self.out,True)
        self.assertEqual(exact.read_bytes(), self.data)
        self.assertEqual(b,1024*64+512*8)
        self.assertEqual(a+b,len(self.data))
        self.assertEqual(g.receive(self.reg,self.pin,self.out,True)[1],0)

    def test_interruption_resume(self):
        def stop(done,total):
            if done>4:
                raise InterruptedError
        with self.assertRaises(InterruptedError):
            g.receive(self.reg,self.pin,self.out,False,stop)
        m = json.loads((self.reg/self.pin).read_text())
        (self.reg/m['chunks'][1][2]).unlink()
        p,n = g.receive(self.reg,self.pin,self.out)
        self.assertEqual(n,512*26+3)
        self.assertEqual(g.digest(p),m['preview'])

    def test_tamper(self):
        early,_ = g.receive(self.reg,self.pin,self.out)
        m = json.loads((self.reg/self.pin).read_text())
        (self.reg/m['chunks'][1][3]).write_bytes(b'bad')
        with self.assertRaises(ValueError):
            g.receive(self.reg,self.pin,self.out,True)
        self.assertEqual(g.digest(early),m['preview'])
        self.assertFalse((self.out/(m['exact']+'.gguf')).exists())
        early.write_bytes(b'bad')
        with self.assertRaises(ValueError):
            g.receive(self.reg,self.pin,self.out,True)

    def test_bit_positions(self):
        for kind,(width,offset,count,mask) in g.LAYOUT.items():
            data = bytes(range(256))*width
            base,delta = g.split(data,kind)
            early = g.decode(kind,len(data),base)
            self.assertEqual(g.decode(kind,len(data),early,delta),data)
            for i,(a,b) in enumerate(zip(data,early)):
                self.assertFalse((a^b) & (255^mask) if offset<=i%width<offset+count else a^b)

    def test_loopback(self):
        app=s.Studio(self.out)
        http,url=s.server(app)
        threading.Thread(target=http.serve_forever,daemon=True).start()
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        with urlopen(url) as r:
            page=r.read().decode()
        token=page.split("'X-Studio':'")[1].split("'")[0]
        with self.assertRaises(HTTPError):
            urlopen(url+'/state')
        with self.assertRaises(HTTPError):
            urlopen(Request(url,headers={'Host':'example.org'}))
        with self.assertRaises(HTTPError):
            urlopen(Request(url+'/action',b'{}',headers={'X-Studio':token,'Origin':'https://example.org'}))
        with urlopen(Request(url+'/state',headers={'X-Studio':token})) as r:
            self.assertEqual(json.load(r)['catalog'],{})
