"""Run once per stage against a private, local Ollama service."""
import json
from pathlib import Path
import sys
import time
from bitloom_cli import studio, ggstage

prompts = [
    ('Answer with only the capital of France.', 'Paris'),
    ('What is 17 times 23? Respond with the number only.', '391'),
    ('Write the chemical formula of water. Use plain ASCII only, no explanation.', 'H2O'),
    ('Complete this Python expression with the result only: len([2, 4, 6, 8])', '4'),
    ('Reply with the next number only: 2, 4, 8, 16,', '32'),
]
def probe(path, stage, out):
    out.mkdir(exist_ok=True,parents=True)
    pin = ggstage.digest(path)
    meta = out/(stage+'-model.json')
    if meta.exists():
        record=json.loads(meta.read_text())
        assert record['sha256']==pin
        name=record['name']
    else:
        start=time.monotonic()
        name=studio.register(path)
        info=studio.api('show',dict(model=name))
        record=dict(sha256=pin,name=name,version=studio.api('version'),details=info['details'],
                    import_including_hash_seconds=time.monotonic()-start,
                    template_sha256=ggstage.sha(info.get('template','').encode()),size=path.stat().st_size)
        meta.write_text(json.dumps(record,indent=2))
    print(record,flush=True)
    for i,(question,expected) in enumerate(prompts):
        dest=out/f'{stage}-prompt{i}.json'
        if dest.exists():
            continue
        prompt=[dict(role='user',content=question)]
        result=studio.chat(name,prompt)
        reply=result['message']['content']
        row=dict(prompt=question,expected=expected,match=reply.strip()==expected,raw=result)
        with dest.open('x') as f:
            json.dump(row,f,indent=2)
        print(question,repr(reply),flush=True)

if __name__=='__main__':
    probe(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
