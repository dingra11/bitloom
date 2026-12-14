"""A prepared registry is the only remote model path in Studio."""
from pathlib import Path
import json
import os
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen
from bitloom_cli import studio, ggstage as g
from bitloom_cli.ggorigin import connection, origin
from bitloom_cli.delivery import BudgetExceeded


class RequiredOnly(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        self.cache=root/'receiver'
        self.reg=root/'registry'
        path=root/'source.gguf'
        block=bytes(range(34))*16
        self.data=b'GGUF'+block*3
        path.write_bytes(self.data)
        self.pin=g.pack(path,self.reg,[('raw',4)]+[('Q8_0',len(block))]*3)
        self.doc=json.loads((self.reg/self.pin).read_bytes())
        self.requests=[]
        http,self.link=origin(self.reg,self.pin,record=lambda *r:self.requests.append(r))
        self.addCleanup(http.server_close)
        self.addCleanup(http.shutdown)
        threading.Thread(target=http.serve_forever,daemon=True).start()
        self.url=connection(self.link)[0]
        self.rx=lambda **kw:g.receive(self.url,self.pin,self.cache,**kw)

    def test_only_needed_content_and_offline_restore(self):
        plan=self.rx(plan=True)
        self.assertEqual(len(self.requests),1)
        self.assertEqual(plan['unique_requests'],2)
        self.assertEqual(plan['remaining_payload_bytes'],4+26*16)
        with self.assertRaises(BudgetExceeded):
            self.rx(max_bytes=4+26*16-1)
        self.assertEqual(len(self.requests),1)
        early,n=self.rx()
        self.assertEqual(n,4+26*16)
        self.assertEqual(len(self.requests),3)
        exact,n=self.rx(exact=True)
        self.assertEqual(n,8*16)
        self.assertEqual(exact.read_bytes(),self.data)
        early.unlink()
        self.assertEqual(self.rx(max_bytes=0)[1],0)
        self.assertEqual(g.digest(early),self.doc['preview'])
        self.assertEqual(len(self.requests),4)

    def test_resume_and_duplicate_from_later_region(self):
        early,_=self.rx()
        early.rename(early.with_suffix('.partial'))
        with early.with_suffix('.partial').open('r+b') as f:
            f.seek(4)
            f.write(b'BAD')
        self.assertEqual(self.rx(max_bytes=0)[1],0)
        h=self.doc['chunks'][1][3]
        (self.cache/(h+'.incoming')).write_bytes((self.reg/h).read_bytes()[:32])
        self.assertEqual(self.rx(exact=True,plan=True)['remaining_payload_bytes'],96)
        self.assertEqual(self.rx(exact=True,max_bytes=96)[1],96)
        self.assertEqual(self.requests[-1],(h,32,96))

    def test_missing_delta_never_triggers_full_fetch(self):
        path,_=self.rx()
        (self.reg/self.doc['chunks'][1][3]).unlink()
        with self.assertRaises(HTTPError):
            self.rx(exact=True)
        self.assertEqual(g.digest(path),self.doc['preview'])
        self.assertEqual(len(self.requests),3)

    def test_no_listing_or_uncatalogued_data(self):
        (self.reg/('b'*64)).write_bytes(b'unrelated')
        for name in ('','../source.gguf','b'*64,'source.gguf'):
            with self.assertRaises(HTTPError):
                urlopen(self.url+'/'+name)

    def test_studio_default_and_reopen(self):
        app=studio.Studio(self.cache)
        self.assertFalse(app.catalog)
        app.connect(self.link)
        self.assertEqual(set(app.catalog),{'preview','exact'})
        self.assertEqual(len(self.requests),1)
        new=studio.Studio(self.cache)
        self.assertEqual(new.pin,self.pin)
        self.assertIsNone(new.state['plan'])
        with patch.object(studio,'api',return_value={}),patch.object(studio,'register',return_value='verified'):
            new.mutex.acquire()
            new.work('load','preview')
            self.assertIn('Check transfer size',new.state['status'])
            self.assertEqual(len(self.requests),1)
            for action in ('plan','load'):
                new.mutex.acquire()
                new.work(action,'preview')
        self.assertEqual(len(self.requests),3)
        self.assertEqual(new.state['name'],'verified')

    def test_links(self):
        for link in ('http://example.com','https://u:p@example.org','https://example.org?a=1',
                     'file:///x','x','https://example.org/#bad'):
            with self.assertRaises(ValueError):
                connection(link+'#'+self.pin)
        with self.assertRaises(ValueError):
            connection('https://example.org/foo.gguf')
        expected = (str(self.reg.resolve()), self.pin)
        self.assertEqual(connection(str(self.reg)+'#'+self.pin), expected)
        if os.name == 'posix':
            # Exercise the /var to /private/var case even on a host with a real /tmp.
            alias = self.reg.parent/'registry-alias'
            alias.symlink_to(self.reg, target_is_directory=True)
            self.assertEqual(connection(str(alias)+'#'+self.pin), expected)
        self.assertEqual(connection('https://example.org/r/#'+self.pin),('https://example.org/r',self.pin))

    def test_no_raw_only_manifest(self):
        self.doc['chunks']=self.doc['chunks'][:1]
        raw=json.dumps(self.doc).encode()
        h=g.sha(raw)
        (self.reg/h).write_bytes(raw)
        with self.assertRaisesRegex(ValueError,'Full download refused'):
            g.receive(self.reg,h,self.cache)
