"""Real Chromium, GGUF packer, registry and receiver. Stub the Ollama API only."""
from pathlib import Path
import json
import sys
import tempfile
import threading
from contextlib import contextmanager
from unittest.mock import patch

import gguf
import numpy as np
from playwright.sync_api import sync_playwright
from bitloom_cli import studio
from bitloom_cli.ggorigin import origin
from bitloom_cli.ggstage import digest

def fixture(path):
    writer=gguf.GGUFWriter(path,'llama')
    for i,kind in enumerate(('Q8_0','Q6_K','Q4_K')):
        width=(34,210,144)[i]
        data=np.random.default_rng(65+i).integers(0,256,size=(4096,width),dtype=np.uint8)
        writer.add_tensor(f'blk.{i}.attn_q.weight',data,raw_dtype=getattr(gguf.GGMLQuantizationType,kind))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

@contextmanager
def ui(app,browser):
    http,url=studio.server(app)
    threading.Thread(target=http.serve_forever,daemon=True).start()
    page=browser.new_page(viewport=dict(width=1280,height=900))
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    try:
        page.goto(url)
        page.locator('#models button' if app.catalog else '#link').first.wait_for()
        yield page
        assert not errors,errors
    finally:
        page.close()
        http.shutdown()
        http.server_close()

def check(chromium,out):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as td, sync_playwright() as pw, patch.object(studio,'api',return_value={}), patch.object(studio,'register',side_effect=lambda p:'bitloom-'+digest(p)[:20]):
        browser=pw.chromium.launch(executable_path=chromium)
        root=Path(td)
        path=root/'fixture.gguf'
        fixture(path)
        sender=studio.Studio(root/'sender',local=path)
        with ui(sender,browser) as p:
            p.click('#inspect')
            p.locator('#layout',has_text='compact').wait_for()
            assert not sender.state['name']
            p.click('#load')
            p.locator('#publisher summary').click()
            p.check('#compact')
            p.click('#prepare')
            p.locator('#prepared:not(:empty)').wait_for()
            exported=sender.state['prepared']
            assert Path(exported['folder'],exported['pin']).is_file()
        requests=[]
        http,link=origin(exported['folder'],exported['pin'],record=lambda *r:requests.append(r))
        threading.Thread(target=http.serve_forever,daemon=True).start()
        client=studio.Studio(root/'client')
        records=[]
        with ui(client,browser) as p:
            assert p.locator('#load').is_hidden() and not requests
            p.fill('#link',link)
            p.click('#connect')
            p.locator('#estimate:not(:empty)').wait_for()
            assert len(requests)==1 and requests[0][0]==exported['pin']
            for i,stage in enumerate(('preview','exact')):
                p.locator('#models button').nth(i).click()
                if i:
                    assert p.locator('#load').is_disabled()
                    p.click('#plan')
                p.locator('#estimate:not(:empty)').wait_for()
                plan=client.state['plan']
                assert plan['profile']=='compact'
                assert plan['stage']==stage
                assert plan['remaining_payload_upper_bound']>0
                if i==0:
                    assert not list(client.root.glob('*.gguf'))
                start=len(requests)
                p.click('#load')
                p.locator('#active',has_text='Exact upgrade' if i else 'Preview').wait_for()
                assert client.state['spent']==plan['remaining_payload_upper_bound']
                assert client.state['selected']==stage
                assert sum(r[2] for r in requests[start:])==client.state['spent']
                records.append(dict(requests=requests[start:],plan=plan,weight_bytes=client.state['spent'],output=digest(client.loaded_path)))
                for w in (1280,390):
                    p.set_viewport_size(dict(width=w,height=900))
                    assert p.evaluate('document.body.scrollWidth<=window.innerWidth')
                    p.set_viewport_size(dict(width=1280,height=900))
            assert digest(client.loaded_path)==digest(path)
            p.screenshot(path=str(out/'connected.png'),full_page=True)
        count=len(requests)
        alternate=root/'alternate.gguf'
        alternate.write_bytes(path.read_bytes()[:-1]+bytes([path.read_bytes()[-1]^255]))
        other=studio.pack(alternate,root/'other')
        opened=studio.Studio(root/'client')
        with ui(opened,browser) as p:
            assert p.locator('#recent option').count()==2
            p.fill('#link',str(root/'other')+'#'+other)
            p.click('#connect')
            p.locator('#recent option').nth(2).wait_for(state='attached')
            assert opened.pin==other and not opened.state['name']
            p.select_option('#recent',value=client.state['link'])
            assert p.locator('#load').is_disabled()
            p.click('#connect')
            p.locator('#estimate',has_text='To fetch 0 B').wait_for()
            assert opened.pin==exported['pin'] and not opened.state['name']
            p.click('#forget')
            p.locator('#saved').wait_for(state='hidden')
            assert not (client.root/'registry.link').exists()
            assert not (client.root/'recent.json').exists()
            assert client.loaded_path.is_file() and len(requests)==count
        http.shutdown()
        http.server_close()
        browser.close()
        log=dict(backend='mocked Ollama, real GGUF fixture and browser',stages=records,
                 source=digest(path),pin=exported['pin'],layouts=[1280,390],script=digest(__file__))
        (out/'registry-ui.json').write_text(json.dumps(log,indent=2))
        print(log)

if __name__=='__main__':
    check(str(Path(sys.argv[1]).resolve()),Path(sys.argv[2]))
