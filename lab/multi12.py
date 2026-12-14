"""Private development benchmark. Use separate new directories for every run."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import sys
import time
import threading
import shutil
import os
from bitloom_cli import ggstage as g,studio
from gguf_probe import prompts

CASES=prompts+[
    ('Write the binary representation of decimal 13. Digits only.','1101'),
    ('Which planet is closest to the Sun? One word only.','Mercury'),
    ('What is the largest prime number less than 20? Digits only.','19'),
    ('Reverse the letters of the lowercase word cat. Output the result only.','tac'),
    ('Evaluate the Python expression 2 ** 5. Output the integer only.','32'),
    ('What is 12 percent of 250? Answer with the number only.','30'),
    ('Which is bigger, 0.9 or 0.11? Give only the larger decimal.','0.9'),
    ('How many seconds are in three minutes? Answer with digits only.','180'),
    ('Output the Python type name of True. Give just the lowercase name.','bool'),
    ('A box has six red and three blue balls. How many balls are in the box? Answer only with a digit.','9'),
    ('Convert 100 Celsius to Fahrenheit. Answer with digits only.','212')
]
OPTIONS=dict(num_ctx=1024,num_predict=16,temperature=0,seed=42,num_thread=4)

def save(p,v):
    with p.open('x') as f:
        json.dump(v,f,indent=2)

def read(p):
    return json.loads(p.read_bytes())

def require(cond,why):
    if not cond:
        raise ValueError(why)

def catalog(key):
    return read(Path(g.__file__).with_name('catalog.json'))[key]

def prepare(key,src,reg,spill,out,spill_bytes=0):
    """Only copies from an authenticated publisher input. Never mutates that input."""
    item=catalog(key)
    require(src.stat().st_size==item['size'] and g.digest(src)==item['pin'],'source hash')
    out.mkdir(parents=True,exist_ok=True)
    require(not (out/'pack.json').exists(),'existing evidence')
    reg.mkdir(parents=True,exist_ok=True)
    spill.mkdir(parents=True,exist_ok=True)
    require(reg.resolve()!=spill.resolve() and not any(spill.iterdir()) and not any(reg.iterdir()),'use new scratch dirs')
    totals=g.inspect_model(src)
    print(totals,flush=True)
    # A small host can put some of the refinement blobs on a second volume.
    # Determine their exact lengths from the source tensor spans.
    remain=spill_bytes
    targets=set()
    for k,length in g.spans(src,compact=True):
        if k=='raw':continue
        unit=g.LAYOUT[k][0]
        while length:
            n=min(length,g.LIMIT//unit*unit)
            targets.add(g.sizes(k,n)[1])
            length-=n
    seen=set()
    def place(done,total):
        nonlocal remain
        if remain<=0:return
        for path in reg.iterdir():
            if path.name in seen:continue
            seen.add(path.name)
            size=path.stat().st_size
            if size in targets and size<=remain:
                shutil.move(path,spill/path.name)
                remain-=size
    start=time.monotonic()
    pin=g.pack(src,reg,report=place,compact=True)
    m=read(reg/pin)
    require(m['exact']==item['pin'],'source changed')
    for h in {c[j] for c in m['chunks'] for j in (2,3) if c[j]}:
        require(g.digest(spill/h if (spill/h).exists() else reg/h)==h,'registry')
    (out/'manifest.json').write_bytes((reg/pin).read_bytes())
    save(out/'pack.json',dict(source=item,pin=pin,layout=totals,pack_and_verify_seconds=time.monotonic()-start,
        script=g.digest(__file__),codec=g.digest(g.__file__)))
    print('verified pack',pin,spill_bytes-remain,flush=True)

def receive(reg,spill,out,dst,exact=False,early=None):
    stage='exact' if exact else 'preview'
    pin=g.digest(out/'manifest.json')
    m=read(out/'manifest.json')
    expected=([c[3] for c in m['chunks'] if c[3]] if exact else [pin]+[c[2] for c in m['chunks']])
    expected=list(dict.fromkeys(expected))
    requests=[]
    dst.mkdir(parents=True,exist_ok=True)
    if exact:
        require(g.digest(early)==m['preview'],'bad preview')
        (dst/early.name).symlink_to(early.resolve())
        shutil.copyfile(out/'manifest.json',dst/(pin+'.json'))
    class Origin(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            k=self.path[1:]
            if k not in expected or 'Range' in self.headers:return self.send_error(404)
            path=spill/k if (spill/k).exists() else reg/k
            n=path.stat().st_size
            requests.append((k,n))
            self.send_response(200)
            self.send_header('Content-Length',str(n))
            self.end_headers()
            with path.open('rb') as f:shutil.copyfileobj(f,self.wfile)
    with ThreadingHTTPServer(('127.0.0.1',0),Origin) as http:
        threading.Thread(target=http.serve_forever,daemon=True).start()
        url='http://127.0.0.1:'+str(http.server_port)
        try:
            start=time.monotonic()
            plan=g.receive(url,pin,dst,exact,plan=True)
            require(len(requests)==int(not exact),'plan')
            path,spent=g.receive(url,pin,dst,exact,max_bytes=plan['remaining_payload_bytes'])
            elapsed=time.monotonic()-start
            repeat=g.receive(url,pin,dst,exact,max_bytes=0)[1]
            require([k for k,n in requests]==expected and repeat==0,'request drift')
            require(g.digest(path)==m[stage] and sum(n for k,n in requests)==spent+plan['manifest_fetched'],'transfer')
            save(out/(stage+'.json'),dict(plan=plan,requests=requests,body_bytes=spent+plan['manifest_fetched'],
                seconds=elapsed,sha256=m[stage],repeat=repeat))
            print(path,spent,elapsed,flush=True)
        finally:
            http.shutdown()

def control(src,path,out):
    """Recreate a11 default preview locally from the exact upgraded GGUF."""
    import hashlib
    require(g.digest(src)==read(out/'manifest.json')['exact'],'exact input')
    # This writes a local control, so its byte estimate excludes the manifest.
    regions=list(g.spans(src))
    h=hashlib.sha256()
    with src.open('rb') as f,path.open('xb') as dst:
        for k,n in regions:
            unit=g.LAYOUT[k][0] if k!='raw' else 1
            while n:
                length=min(n,g.LIMIT//unit*unit)
                block=f.read(length)
                encoded,delta=g.split(block,k)
                preview=g.decode(k,length,encoded)
                require(not delta or g.decode(k,length,preview,delta)==block,'baseline')
                dst.write(preview)
                h.update(preview)
                n-=length
    require(path.stat().st_size==src.stat().st_size,'control size')
    save(out/'standard.json',dict(sha256=h.hexdigest(),mode='local control only'))
    print(h.hexdigest(),flush=True)

def probe(path,out,stage):
    digest=g.digest(path)
    require(digest==read(out/(stage+'.json'))['sha256'],'wrong stage')
    name=studio.register(path)
    info=studio.api('show',dict(model=name))
    meta=out/(stage+'-ollama.json')
    if not meta.exists():
        save(meta,dict(model=name,sha256=digest,template=g.sha(info['template'].encode()),
            details=info['details'],version=studio.api('version'),options=OPTIONS))
    else:
        require(read(meta)['model']==name,'identity')
    print(name,stage,flush=True)
    for i,(question,want) in enumerate(CASES):
        target=out/f'{stage}-{i:02}.json'
        if target.exists():continue
        response=studio.api('chat',dict(model=name,stream=False,keep_alive='3m',
            options=OPTIONS,messages=[dict(role='user',content=question)]))
        reply=response['message']['content'].strip()
        save(target,dict(question=question,expected=want,match=reply==want,raw=response))
        print(i,repr(reply),reply==want,flush=True)
    studio.api('generate',dict(model=name,keep_alive=0,stream=False))

if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='pack':
        prepare(args[0],*map(Path,args[1:5]),int(args[5]))
    elif op=='preview':
        receive(*map(Path,args))
    elif op=='exact':
        receive(*map(Path,args[:4]),True,Path(args[4]))
    elif op=='control':
        control(*map(Path,args))
    elif op=='probe':
        probe(Path(args[0]),Path(args[1]),args[2])
    else:raise ValueError('Expected pack, preview, exact, control or probe')
