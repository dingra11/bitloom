"""Run with the installed Studio environment on PATH. No model download."""
import hashlib
import json
from pathlib import Path
from subprocess import check_output, Popen, PIPE
import tempfile
import gguf
import numpy as np


def cli(*args):
    return check_output(['bitloom-gguf',*args],text=True).strip()


def verify(root):
    src=root/'test.gguf'
    reg=root/'blobs'
    dst=root/'cache'
    w=gguf.GGUFWriter(src,'llama')
    data=np.arange(34*2048,dtype=np.uint8).reshape(-1,34)
    w.add_tensor('blk.0.attn_q.weight',data,raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    full=src.read_bytes()
    pin=cli('pack',src,reg)
    src.unlink()
    results={}
    with Popen(['bitloom-gguf','serve',reg,pin,'--port','0'],stdout=PIPE,text=True) as proc:
        try:
            addr,h=proc.stdout.readline().strip().split('#')
            assert h==pin
            for stage in ('preview','exact'):
                args=(stage,addr,pin,dst)
                plan=json.loads(cli(*args,'--plan'))
                n=plan['remaining_payload_bytes']
                line=cli(*args,'--max-bytes',str(n))
                assert line.endswith(' '+str(n)+' payload bytes')
                output=Path(line.rsplit(' ',3)[0]).read_bytes()
                assert (stage=='exact')==(output==full)
                assert cli(*args,'--max-bytes','0').endswith(' 0 payload bytes')
                results[stage]=dict(payload=n,manifest=plan['manifest_fetched'],repeat=0,
                                    digest=hashlib.sha256(output).hexdigest())
        finally:
            proc.terminate()
    print(json.dumps(dict(source=hashlib.sha256(full).hexdigest(),size=len(full),stages=results),indent=2))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        verify(Path(t))
