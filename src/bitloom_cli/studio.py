"""Local Bitloom browser and Ollama bridge. No cloud inference."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import threading
from urllib.request import Request, ProxyHandler, build_opener
import webbrowser
from .ggstage import receive, check, digest, pack, inspect_model

from .ggorigin import connection
from .delivery import atomic
HOST = 'http://127.0.0.1:11434'


def api(route, body=None):
    req = Request(HOST+'/api/'+route, headers={'Content-Type':'application/json'},
                  data=None if body is None else json.dumps(body).encode())
    with build_opener(ProxyHandler({})).open(req, timeout=600) as response:
        return json.load(response)


def register(path):
    with path.open('rb') as f:
        if f.read(4) != b'GGUF':
            raise ValueError('Invalid GGUF')
    name = 'bitloom-'+digest(path)[:20]
    tags = api('tags')['models']
    if not any(x['name'] == name+':latest' for x in tags):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base/'model.gguf').symlink_to(path.resolve())
            (base/'Modelfile').write_text('FROM ./model.gguf\n')
            result = subprocess.run(['ollama','create',name,'-f','Modelfile'], cwd=tmp,
                        env=dict(os.environ, OLLAMA_HOST=HOST), capture_output=True, timeout=3600)
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors='replace')[-400:])
    info = api('show', {'model':name})
    if 'sha256:'+digest(path) not in info.get('modelfile','').replace('sha256-', 'sha256:'):
        raise ValueError('Ollama did not confirm the expected model digest')
    return name


def chat(name, messages, *, low_memory=False):
    options=dict(num_ctx=2048,num_predict=256,temperature=0,seed=42)
    if low_memory:
        options.update(num_ctx=1024,num_batch=32,use_mmap=True)
    return api('chat',dict(model=name,messages=messages,stream=False,keep_alive=0,options=options))


class Studio:
    def __init__(self, root, registry=None, pin=None, local=None, reuse_pin=None, max_bytes=None, *, low_memory=False):
        self.reuse_pin,self.max_bytes=reuse_pin,max_bytes
        self.loaded_path=None
        self.root, self.registry, self.pin, self.local = root, registry, pin, local
        self.mutex = threading.Lock()
        self.state = dict(busy=False, status='Ready', progress=0, name='', history=[], spent=0)
        self.catalog={}
        self.profile=root/'registry.link'
        self.state.update(editable=not local and not registry,link='',plan=None)
        if self.state['editable'] and self.profile.is_file():
            try:
                self.registry,self.pin=connection(self.profile.read_text())
            except (ValueError,OSError):
                self.state.update(status='Invalid saved link. Paste a new one.')
        self.recent=root/'recent.json'
        self.state.update(recent=[],inspection=None,low_memory=low_memory,
                          directory=[],listing='',selected_source='')
        self.sources={}
        self.state.update(inventory=[],inventory_repo='',inventory_note='',estimate='',estimated_key='',owner_link='')
        self.entries={}
        if self.state['editable'] and self.recent.is_file():
            try:
                links=json.loads(self.recent.read_text())
                if isinstance(links,list) and len(links)<=12:
                    for link in links:
                        if isinstance(link,str):
                            connection(link)
                            self.state['recent'].append(link)
            except (OSError,ValueError):
                self.state.update(recent=[])
        if self.registry:
            self.configure(self.registry,self.pin)
        if local:
            self.catalog = {'file':dict(name=local.name, size=local.stat().st_size,quant='Local GGUF')}

    def configure(self,reg,pin):
        self.registry,self.pin=reg,pin
        self.state.update(link=str(reg)+'#'+pin)
        self.catalog={k:dict(name=v,size=0,quant='Bitloom') for k,v in
                      [('preview','01 · Preview'),('exact','02 · Exact upgrade')]}

    def discover(self,value):
        from .hub import discover
        from .bundle import candidates
        from .direct import label, ORDER
        if not self.state['editable']:
            raise ValueError('This session is pinned')
        self.sources={}
        self.state.update(inventory=[],inventory_repo='',inventory_note='',estimate='',estimated_key='',owner_link='')
        info=discover(value.strip())
        choices=[]
        for row in candidates(info):
            key=row['pin']
            self.sources[key]=row
            choices.append(dict(key=key,rank=ORDER.index(label(row)) if label(row) in ORDER else -1,label=f"{row['file']} · {len(row['parts'])} file(s) · {row['size']:,} B",size=row['size']))
        msg=f"{len(choices)} complete candidates · {info['metadata_bytes']:,} B metadata"
        if not choices:
            msg='No eligible GGUF set. Check for missing shards, projectors or safetensors.'
        self.state.update(inventory=choices,inventory_repo=info['repo'],inventory_note=msg,
                          status='Public source lookup complete')

    def estimate_source(self,key):
        from .bundle import estimate
        self.state.update(estimate='',estimated_key='',owner_link='')
        if key not in self.sources:
            raise ValueError('List the repository again')
        details=estimate(self.sources[key])
        lines=[details['source']['file'],details['architecture']+' · '+str(details['tensor_count'])+' tensors',
               f"Prefix read   {details['prefix_bytes']:,} B"]
        for name,profile in details['profiles'].items():
            text=f"{profile['base_bytes']:,} B" if profile['eligible'] else 'Unavailable'
            lines.append(name.capitalize()+' preview   '+text)
        lines.append('Source estimates only. Installation requires a prepared registry.')
        self.state.update(estimate='\n'.join(lines),status='Source inspected',estimated_key=key if details['profiles']['standard']['eligible'] else '')

    def build_source(self,value):
        from .bundle import prepare
        if not self.state['editable'] or not value or value!=self.state['estimated_key'] or value not in self.sources:
            raise ValueError('Inspect the selected model before preparing it.')
        spec=self.sources[value]
        limit=spec['size'] if self.max_bytes is None else min(spec['size'],self.max_bytes)
        self.state.update(status='Reading full owner source and verifying model',owner_link='')
        result=prepare(spec,self.root/'owner-registry',limit)
        self.browse(result['catalog_link'])
        self.state.update(owner_link=result['catalog_link'],status=f"Catalog ready · {result['source_bytes']:,} owner bytes read. Select a model from the catalog.")

    def browse(self,value):
        from .hub import catalog
        if not self.state['editable']:
            raise ValueError('This session is pinned')
        self.entries={}
        self.state.update(plan=None,directory=[],listing='')
        entries,spent=catalog(value,self.root,self.max_bytes)
        reg,pin=connection(value)
        labels=[]
        for i,entry in enumerate(entries):
            info=entry['source']
            label=f"{info['repo']} · {info['file']} · {entry['profile']} · {info['revision'][:10]}"
            key=f'{pin}/{i}'
            labels.append(dict(key=key,label=label))
            self.entries[key]=(reg,entry,label)
        self.state.update(directory=labels,listing=value.strip(),
                          status=f'{len(labels)} prepared models · {spent:,} catalog bytes read')

    def choose_entry(self,key):
        from .hub import bind
        if not self.state['editable'] or key not in self.entries:
            raise ValueError('Browse the catalog again')
        self.state.update(plan=None)
        reg,entry,label=self.entries[key]
        cost=bind(reg,entry,self.root,self.max_bytes)
        self.connect(reg+'#'+entry['pin'],cost)
        self.state.update(selected_source=label)

    def connect(self,value,previous_bytes=0):
        if not self.state['editable']:
            raise ValueError('This session is pinned')
        self.state.update(plan=None)
        reg,pin=connection(value)
        remaining=None if self.max_bytes is None else self.max_bytes-previous_bytes
        plan=receive(reg,pin,self.root,max_bytes=remaining,plan=True)
        plan['manifest_fetched']+=previous_bytes
        link=reg+'#'+pin
        recent=[link]+[r for r in self.state['recent'] if r!=link][:11]
        atomic(self.recent,json.dumps(recent).encode())
        atomic(self.profile,link.encode())
        self.state.update(recent=recent)
        self.loaded_path=None
        self.state.update(name='',history=[],selected=None,spent=0,prepared=None,
                          plan=plan,selected_source='',status='Preview size checked')
        self.configure(reg,pin)

    def prepare(self,compact=False):
        """Build a private directory on this machine, without any network access."""
        from importlib.util import find_spec
        if not find_spec('gguf'):
            raise ValueError('Install gguf==0.19.0 in the Studio environment first.')
        if self.registry or not self.loaded_path:
            raise ValueError('First import a trusted full GGUF.')
        path=self.loaded_path
        if self.state['name']!='bitloom-'+digest(path)[:20]:
            raise ValueError('Loaded file has changed')
        folder=self.root/'private-registry'
        folder.mkdir(exist_ok=True,parents=True)
        if shutil.disk_usage(folder).free<path.stat().st_size+(16<<20):
            raise OSError('Insufficient free space to prepare a second copy')
        self.state.update(status='Preparing a local registry')
        pin=pack(path,folder,report=self.progress,compact=compact)
        self.state.update(prepared=dict(pin=pin,folder=str(folder.resolve())),
                          status='Registry ready on this computer')

    def start(self, action, value):
        if not self.mutex.acquire(False):
            return False
        if action=='load' and self.registry:
            plan=self.state.get('plan')
            if not plan or value!=plan['stage']+'#'+self.pin+'#'+str(plan['remaining_payload_bytes']):
                self.state.update(status='Check transfer size before installing.')
                self.mutex.release()
                return False
            value=plan['stage']
        self.state.update(busy=True, status='Checking request', progress=0)
        threading.Thread(target=self.work, args=(action,value), daemon=True).start()
        return True

    def approved_limit(self,plan):
        shown=plan['remaining_payload_bytes']
        return shown if self.max_bytes is None else min(shown,self.max_bytes)

    def progress(self, done, total):
        self.state.update(progress=round(100*done/total, 1))

    def work(self, action, value):
        try:
            if action=='direct':
                from .direct import install,size
                key,budget,attempt=value.split(':')
                if not self.state['editable'] or key not in self.sources:
                    raise ValueError('List a public file first')
                cap=size(budget+'GB')
                if self.max_bytes is not None:
                    cap=min(cap,self.max_bytes)
                old=getattr(self,'direct_path',None) if attempt=='yes' else None
                if attempt=='yes' and not old:
                    raise ValueError('Load a direct model first')
                self.state.update(status='Downloading selected GGUF',spent=0)
                m=install(self.sources[key],cache_dir=self.root/'direct',
                          max_download=cap,reuse=old,progress=self.progress)
                self.state.update(status='Opening in Ollama',spent=m.downloaded_bytes,progress=100)
                name=register(m.path)
                self.direct_path=self.loaded_path=m.path
                self.state.update(name=name,status='Ready to chat',selected='direct',
                                  direct_file=self.sources[key]['file'],history=[],prepared=None)
                return
            if action=='build_source':
                self.build_source(value)
                return
            if action=='discover':
                self.discover(value)
                return
            if action=='estimate':
                self.estimate_source(value)
                return
            if action=='browse':
                self.browse(value)
                return
            if action=='choose':
                self.choose_entry(value)
                return
            if action=='connect':
                self.connect(value)
                return
            if action=='forget' and self.state['editable']:
                self.profile.unlink(missing_ok=True)
                self.recent.unlink(missing_ok=True)
                self.registry=self.pin=self.loaded_path=None
                self.catalog={}
                self.entries={}
                self.state.update(recent=[],link='',name='',plan=None,history=[],selected=None,
                                  directory=[],listing='',selected_source='',
                                  status='Saved links cleared. Cached models retained.')
                return
            if action=='inspect' and self.local:
                details=inspect_model(self.local)
                self.state.update(inspection=details,status='Checked local GGUF layout')
                return
            if action=='prepare':
                self.prepare(value=='compact')
                return
            if action=='plan' and self.registry and value in self.catalog:
                self.state.update(plan=None)
                details=receive(self.registry,self.pin,self.root,value=='exact',
                                reuse_pin=self.reuse_pin,max_bytes=self.max_bytes,plan=True)
                self.state.update(plan=details,status='Checked local files and manifest')
                return
            if action == 'clear':
                self.state.update(history=[],status='Conversation cleared')
                return
            try:
                api('version')
            except OSError:
                raise RuntimeError('Open the Ollama app or run ollama serve, then retry.')
            if action == 'load' and value in self.catalog:
                plan=self.state.get('plan')
                if self.registry and (not plan or plan['stage']!=value):
                    raise ValueError('Check transfer size before installing.')
                self.state.update(status='Preparing verified GGUF',spent=0,plan=None)
                if self.registry:
                    path, spent = receive(self.registry,self.pin,self.root,value=='exact',self.progress,
                                          reuse_pin=self.reuse_pin,
                                          max_bytes=self.approved_limit(plan))
                elif self.local:
                    path, spent = self.local, 0
                else:
                    raise ValueError('Connect a prepared registry first.')
                self.state.update(status='Importing into Ollama',spent=spent,progress=100)
                name = register(path)
                self.loaded_path=path
                self.state.update(status='Ready to chat',name=name,history=[],selected=value,prepared=None)
            elif action == 'ask' and self.state['name'] and 0 < len(value.strip()) <= 4000:
                self.state.update(status='Generating locally')
                history = self.state['history'] + [dict(role='user',content=value)]
                answer = chat(self.state['name'],history[-7:],low_memory=self.state['low_memory'])
                self.state.update(history=history+[dict(role='assistant',content=answer['message']['content'])],
                                  status='Ready to chat')
            else:
                raise ValueError('Choose a model and enter up to 4,000 characters.')
        except Exception as exc:
            self.state.update(status='Error · '+str(exc)[:500])
        finally:
            self.state.update(busy=False)
            self.mutex.release()


def server(app, port=0):
    token = secrets.token_hex(24)
    html = Path(__file__).with_name('studio.html').read_text().replace('__TOKEN__',token)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, content='application/json'):
            self.send_response(200)
            self.send_header('Content-Type',content+'; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Security-Policy',
                "default-src 'self'; frame-ancestors 'none'; script-src 'nonce-"+token+"'; style-src 'unsafe-inline'; base-uri 'none'")
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            return self.headers.get('Host') == address

        def do_GET(self):
            if self.allowed() and self.path=='/':
                self.reply(html.encode(),'text/html')
            elif self.allowed() and self.path=='/state' and self.headers.get('X-Studio')==token:
                self.reply(json.dumps(dict(app.state,catalog=app.catalog)).encode())
            else:
                self.send_error(403)

        def do_POST(self):
            if not (self.allowed() and self.headers.get('Origin')=='http://'+address
                    and self.headers.get('X-Studio')==token and self.path=='/action'):
                return self.send_error(403)
            try:
                n = int(self.headers.get('Content-Length','0'))
                if not 0 < n <= 20000:
                    raise ValueError
                data = json.loads(self.rfile.read(n))
                if not isinstance(data['value'],str) or data['action'] not in ('direct','build_source','discover','estimate','browse','choose','connect','load','ask','clear','prepare','plan','forget','inspect'):
                    raise ValueError
                self.reply(json.dumps(app.start(data['action'],data['value'])).encode())
            except (KeyError,TypeError,ValueError):
                self.send_error(400)
    http = ThreadingHTTPServer(('127.0.0.1',port),Handler)
    address = '127.0.0.1:'+str(http.server_port)
    return http, 'http://'+address


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--registry')
    g.add_argument('--file',type=Path)
    p.add_argument('--pin')
    p.add_argument('--reuse-pin',help='Old revision pin in the same cache')
    p.add_argument('--max-bytes',type=int,help='Maximum registry payload per operation')
    p.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'bitloom'/'studio')
    p.add_argument('--no-browser',action='store_true')
    p.add_argument('--low-memory',action='store_true',help='Request memory mapping, a batch of 32 and a 1024-token context')
    args = p.parse_args()
    if bool(args.registry)!=bool(args.pin):
        p.error('--registry and --pin are required together')
    if args.pin:
        reg=args.registry if '://' in args.registry else str(Path(args.registry).expanduser().resolve())
        args.registry,args.pin=connection(reg+'#'+args.pin)
    if (args.file and args.max_bytes is not None) or (args.reuse_pin and not args.registry):
        p.error('--max-bytes and --reuse-pin apply to registry transfers only')
    if args.max_bytes is not None and args.max_bytes<0:
        p.error('Invalid byte budget')
    if args.reuse_pin:
        check(args.reuse_pin)
    http, url = server(Studio(args.cache,args.registry,args.pin,args.file,args.reuse_pin,args.max_bytes,low_memory=args.low_memory))
    print(url,flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        http.serve_forever()
    except KeyboardInterrupt:
        http.server_close()
