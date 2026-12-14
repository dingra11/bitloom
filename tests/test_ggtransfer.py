"""Adversarial and live network tests for GGUF registry mode."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from unittest import TestCase
from unittest.mock import patch
from bitloom_cli import ggstage as g
from bitloom_cli import ggtransfer as rx
from bitloom_cli.delivery import BudgetExceeded





class Transfer(TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.reg=self.root/'registry'
        self.cache=self.root/'cache'
        self.source=self.root/'input.gguf'
        self.data=b'GGUF'+os.urandom(34*8192)+os.urandom(210*4096)
        self.regions=[('raw',4),('Q8_0',34*8192),('Q6_K',210*4096)]
        self.source.write_bytes(self.data)
        self.pin=g.pack(self.source,self.reg,self.regions)
        self.meta=(self.reg/self.pin).read_bytes()
        self.doc=json.loads(self.meta)
        self.requests=[]

    def receive(self,**kw):
        return g.receive(self.reg,self.pin,self.cache,**kw)

    def serve(self):
        test=self
        folder=self.reg
        class Origin(BaseHTTPRequestHandler):
            def log_message(self,*args):
                pass
            def do_GET(self):
                key=self.path[1:]
                data=(folder/key).read_bytes()
                offset=int(self.headers.get('Range','bytes=0-')[6:-1])
                if getattr(test,'ignore',False):
                    offset=0
                test.requests.append((key,offset))
                self.send_response(206 if offset else 200)
                if offset:
                    lower=offset+int(getattr(test,'bad_range',False))
                    self.send_header('Content-Range',f'bytes {lower}-{len(data)-1}/{len(data)}')
                self.send_header('Content-Length',str(len(data)-offset))
                self.end_headers()
                self.wfile.write(data[:65536] if test.interrupt and len(data)>65536 else data[offset:])
        server=ThreadingHTTPServer(('127.0.0.1',0),Origin)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        self.reg=f'http://127.0.0.1:{server.server_port}'
        self.interrupt=True
        with self.assertRaises(EOFError):
            self.receive()
        self.interrupt=False

    def test_real_range_and_invalid_offset(self):
        self.serve()
        key=self.doc['chunks'][1][2]
        self.assertEqual((self.cache/(key+'.incoming')).stat().st_size,65536)
        self.bad_range=True
        with self.assertRaises(ValueError):
            self.receive()
        self.bad_range=False
        total=self.receive(plan=True)['remaining_payload_upper_bound']
        with self.assertRaises(BudgetExceeded):
            self.receive(max_bytes=0)
        count=len(self.requests)
        installed,spent=self.receive(max_bytes=total-65536)
        self.assertEqual(self.requests[count],(key,65536))
        self.assertEqual(spent,total-65536)
        self.assertEqual(g.digest(installed),self.doc['preview'])

    def test_range_ignored(self):
        self.serve()
        self.ignore=True
        with self.assertRaises(BudgetExceeded):
            self.receive(max_bytes=26*8192-65536)
        with self.assertRaisesRegex(ValueError,'ignored Range'):
            self.receive()
        self.ignore=False
        self.assertEqual(self.receive()[1],26*8192+146*4096-65536)

    def test_revision_reuse_and_budget(self):
        original,_=self.receive()
        full,_=self.receive(exact=True)
        updated=self.data[:-1]+bytes([self.data[-1]^1])
        self.source.write_bytes(updated)
        old=self.pin
        self.pin=g.pack(self.source,self.reg,self.regions)
        plan=self.receive(plan=True,reuse_pin=old)
        self.assertEqual(plan['reused_revision_bytes'],4+8192*34)
        self.assertEqual(plan['remaining_payload_upper_bound'],4096*146)
        for row in self.doc['chunks'][:2]:
            for key in row[2:4]:
                if key:
                    (self.reg/key).unlink()
        self.assertEqual(self.receive(reuse_pin=old,max_bytes=4096*146)[1],4096*146)
        upgraded,n=self.receive(exact=True,reuse_pin=old)
        self.assertEqual(upgraded.read_bytes(),updated)
        self.assertEqual(n,4096*64)
        self.assertEqual(full.read_bytes(),self.data)
        self.assertEqual(g.digest(original),self.doc['preview'])

    def test_corrupted_prior_revision(self):
        path,_=self.receive()
        path.write_bytes(b'corrupt')
        old=self.pin
        self.source.write_bytes(b'GGUF'+os.urandom(len(self.data)-4))
        self.pin=g.pack(self.source,self.reg,self.regions)
        with self.assertRaisesRegex(ValueError,'Earlier version'):
            self.receive(reuse_pin=old)

    def test_limits_and_schema(self):
        with self.assertRaises(BudgetExceeded):
            self.receive(max_bytes=0)
        self.assertEqual(self.receive(max_bytes=len(self.meta),plan=True)['manifest_fetched'],len(self.meta))
        with patch.object(rx.shutil,'disk_usage') as disk:
            disk.return_value.free=1
            with self.assertRaises(OSError):
                self.receive()
        self.assertFalse(list(self.cache.glob('*.partial')))
        for bad in [True,-1,0,1<<34,1.0]:
            self.doc['chunks'][1][1]=bad
            raw=json.dumps(self.doc).encode()
            with self.assertRaises(ValueError):
                rx.parse(raw,g.sha(raw))
        with self.assertRaises(ValueError):
            raw=b'{"chunks":[],"chunks":[]}'
            rx.parse(raw,g.sha(raw))

    def test_retains_following_chunks_after_damage(self):
        p,_=self.receive()
        damaged=p.with_suffix('.partial')
        p.replace(damaged)
        with damaged.open('r+b') as f:
            f.write(b'FAIL')
        (self.reg/self.doc['chunks'][1][2]).unlink()
        self.assertEqual(self.receive()[1],4)

    def test_serialized_writers(self):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(2) as pool:
            results=list(pool.map(lambda _:self.receive(),range(2)))
        self.assertEqual(results[0][0],results[1][0])
        self.assertEqual(min(n for _,n in results),0)


