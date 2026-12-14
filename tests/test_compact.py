"""Bit and byte accounting for the optional Q4_K preview."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
from bitloom_cli import ggstage as g


class Compact(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)
        self.src=self.root/'test.gguf'
        self.reg=self.root/'reg'
        self.cache=self.root/'receiver'

    def write(self,kinds):
        import gguf
        w=gguf.GGUFWriter(self.src,'llama')
        rng=np.random.default_rng(1337)
        for i,kind in enumerate(kinds):
            width=g.LAYOUT[kind][0]
            data=rng.integers(0,256,size=(129,width),dtype=np.uint8)
            w.add_tensor(f'blk.{i}.attn_q.weight',data,raw_dtype=getattr(gguf.GGMLQuantizationType,kind))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    def test_codes_and_independent_bit_order(self):
        data=np.arange(144*256,dtype=np.int32).astype(np.uint8).reshape(-1,144)
        data[:,16:]=np.arange(256,dtype=np.uint8)[:,None]
        base,delta=g.split(data.tobytes(),'Q4_K')
        self.assertEqual(len(base),112*256)
        self.assertEqual(len(delta),32*256)
        out=g.decode('Q4_K',data.size,base)
        self.assertEqual(g.decode('Q4_K',data.size,out,delta),data.tobytes())
        view=np.frombuffer(out,np.uint8).reshape(-1,144)
        np.testing.assert_array_equal(view[:,:16],data[:,:16])
        for i in range(256):
            lo,hi=i%16,i//16
            center=lambda v:v//2*2+int(v<8)
            self.assertTrue(np.all(view[i,16:]==center(lo)+16*center(hi)))
            self.assertEqual(delta[i*32],85*((lo%2)+2*(hi%2)))
        with self.assertRaises(ValueError):
            g.sizes('Q4_K',145)

    def test_mixed_control_and_upgrade(self):
        self.write(['Q4_K','Q6_K','Q8_0'])
        inspection=g.inspect_model(self.src)
        self.assertEqual(inspection['layouts']['Q4_K'],129*144)
        for compact,stage in [(False,'standard'),(True,'compact')]:
            pin=g.pack(self.src,self.reg,compact=compact)
            m=json.loads((self.reg/pin).read_text())
            self.assertEqual(any(c[0]=='Q4_K' for c in m['chunks']),compact)
            cache=self.cache/stage
            plan=g.receive(self.reg,pin,cache,plan=True)
            self.assertEqual(plan['profile'],stage)
            estimated=inspection['profiles'][stage]
            self.assertEqual(plan['remaining_payload_bytes'],estimated['base_bytes'])
            early,first=g.receive(self.reg,pin,cache)
            self.assertNotEqual(early.read_bytes(),self.src.read_bytes())
            path,extra=g.receive(self.reg,pin,cache,True)
            self.assertEqual(path.read_bytes(),self.src.read_bytes())
            self.assertEqual(extra,estimated['upgrade_bytes'])
            self.assertEqual(first+extra,self.src.stat().st_size)
            self.assertEqual(g.receive(self.reg,pin,cache,True,max_bytes=0)[1],0)

    def test_q4_only_fails_closed_for_standard(self):
        self.write(['Q4_K'])
        profiles=g.inspect_model(self.src)['profiles']
        self.assertFalse(profiles['standard']['supported'])
        self.assertTrue(profiles['compact']['supported'])
        with self.assertRaisesRegex(ValueError,'eligible'):
            g.pack(self.src,self.reg)
        self.assertFalse(self.reg.exists())
        pin=g.pack(self.src,self.reg,compact=True)
        g.receive(self.reg,pin,self.cache)
        self.assertEqual(g.receive(self.reg,pin,self.cache,True)[0].read_bytes(),self.src.read_bytes())

    def test_fail_before_read_for_corrupt_delta(self):
        self.write(['Q4_K'])
        pin=g.pack(self.src,self.reg,compact=True)
        early,_=g.receive(self.reg,pin,self.cache)
        m=json.loads((self.reg/pin).read_text())
        key=next(c[3] for c in m['chunks'] if c[3])
        (self.reg/key).write_bytes(bytes(32*129))
        with self.assertRaisesRegex(ValueError,'digest'):
            g.receive(self.reg,pin,self.cache,True)
        self.assertEqual(g.digest(early),m['preview'])
        self.assertFalse((self.cache/(m['exact']+'.gguf')).exists())
