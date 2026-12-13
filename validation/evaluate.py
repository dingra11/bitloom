"""One fixed-sample evaluation. No optimizer, checkpoint search or offset fitting."""
from contextlib import nullcontext
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import traceback
import zipfile
import subprocess
import numpy as np

from bitloom_cli import cli, correction, model, rotation, sfcodec as codec
import holdout

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'


def write(name, data):
    (OUT/name).write_text(json.dumps(data,allow_nan=False,indent=1))


def pack():
    dest = HERE/'SpectraFold_Final_results.zip'
    with zipfile.ZipFile(dest.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.iterdir()):
            if f.is_file():
                z.write(f,f.name)
        for name in ('evaluate.py','holdout.py','used_ids.json','hashes.json','profile.json'):
            z.write(HERE/name,'protocol/'+name)
    dest.with_suffix('.part').replace(dest)


def load_corrections(profile, origin, source):
    if not source.is_dir() and codec.digest(source) != profile['development_archives'][profile['source']]:
        raise ValueError('Unexpected results archive')
    with (nullcontext(None) if source.is_dir() else zipfile.ZipFile(source)) as z:
        for name, meta in codec.sidecars(profile).items():
            data=z.read(meta['member']) if z is not None else (source/name).read_bytes()
            if len(data)!=meta['bytes'] or hashlib.sha256(data).hexdigest()!=meta['sha256']:
                raise ValueError('Wrong frozen correction')
            (origin/name).write_bytes(data)


def evaluate(net,tok,data,device,tag,amount,full,offset=None):
    import torch
    import torch.nn.functional as F
    print('Scoring',tag,flush=True)
    def enc(text):
        return tok.encode(text,add_special_tokens=False).ids
    letters=[enc(x) for x in 'ABCD']
    assert all(len(v)==1 for v in letters)
    probes=[]
    for key,q,opts,_ in data['arc']:
        for order in rotation.orders(key):
            text=q+'\n'+'\n'.join(k+'. '+opts[i] for k,i in zip('ABCD',order))
            probes.append(enc(model.prompt(text+'\nReply with just one letter: A, B, C or D.')))
    with torch.inference_mode():
        ids=torch.tensor([v[0] for v in letters],device=device)
        scores=torch.empty((len(probes),4),device=device)
        head=net.get_output_embeddings().weight.index_select(0,ids)
        order=sorted(range(len(probes)),key=lambda i:len(probes[i]))
        for start in range(0,len(order),8):
            idx=order[start:start+8]
            seq=[probes[j] for j in idx]
            width=max(map(len,seq))
            # Causal attention at the last real token cannot see right padding.
            x=torch.tensor([s+[0]*(width-len(s)) for s in seq],device=device)
            h=net.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state
            last=h[torch.arange(len(idx),device=device),[len(s)-1 for s in seq]]
            scores[idx]=F.linear(last,head)
        raw=scores.cpu().numpy().reshape(-1,5,4)
        assert np.isfinite(raw).all()
        pred=(raw+correction.offset(offset)).argmax(-1)
        rows=[[key,'ABCD'.index(g),p.tolist()] for (key,q,o,g),p in zip(data['arc'],pred)]
        losses=[]
        for passage in data['wiki']:
            t=torch.tensor([enc(passage)[:128]],device=device)
            logits=net(input_ids=t,attention_mask=torch.ones_like(t),use_cache=False).logits[0,:-1]
            loss=F.cross_entropy(logits.float(),t[0,1:],reduction='none')
            if not torch.isfinite(loss).all():
                raise FloatingPointError(tag)
            losses.append(loss.cpu().tolist())
    count=sum(map(len,losses))
    nll=math.fsum(map(math.fsum,losses))/count
    metrics=rotation.metrics(rows)
    ppl=math.exp(nll)
    fits=amount is not None and amount<=640000000 and amount*5<=full*2
    summary=dict(condition=tag,bytes=amount,within_budget=fits,**metrics,
                 wiki_tokens=count,wiki_nll=nll,wiki_ppl=ppl,
                 target_met=fits and metrics['balanced_pct']>=85 and ppl<=25)
    write('result_'+tag+'.json',dict(summary=summary,rows=rows,raw=raw.tolist(),
          offset=correction.offset(offset).tolist() if offset else None,token_nll=losses))
    pack()
    print(summary,flush=True)
    return summary


def main(source):
    if not __debug__:
        raise RuntimeError('Do not use -O')
    import torch
    import transformers
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for the scheduled validation')
    profile_path=HERE/'profile.json'
    profile=json.loads(profile_path.read_bytes())
    for name,digest in profile['validation_sha256'].items():
        assert codec.digest(HERE/name)==digest
    assert codec.digest(HERE/profile['wheel'])==profile['wheel_sha256']
    assert (holdout.N_ARC,holdout.N_WIKI)==(400,64)
    write('run.json',dict(gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
          transformers=transformers.__version__,numpy=np.__version__,python=sys.version,
          profile_sha256=codec.digest(profile_path)))
    with tempfile.TemporaryDirectory() as tmp:
        origin=Path(tmp)/'origin'
        client=Path(tmp)/'client'
        print('Building frozen model',flush=True)
        build=cli.build(origin,None)
        gc.collect()
        write('build.json',build)
        pin=build['manifest_sha256']
        load_corrections(profile,origin,source)
        transfers=[]
        with codec.local_publisher(origin) as url:
            for bits in (3,4,8):
                frozen=profile if bits==3 else None
                row=codec.fetch(url,client,bits,pin,frozen)
                row['repeat_bytes']=codec.fetch(url,client,bits,pin,frozen)['delta_bytes']
                assert row['repeat_bytes']==0
                if bits==3:
                    assert row['delta_bytes']==profile['expected_bytes']
                    codec.verify_profile(client,profile)
                else:
                    assert row['added']==[codec.FILES[bits]]
                transfers.append(row)
        counts=codec.sizes(client)
        assert counts[8]==profile['full_bytes']
        assert sum(r['delta_bytes'] for r in transfers)==counts[8]+profile['expected_bytes']-counts[3]
        write('transfer.json',transfers)
        shutil.copyfile(client/codec.INDEX,OUT/'manifest.json')
        shutil.copyfile(client/'LICENSE',OUT/'QWEN_LICENSE.txt')
        # Exercise a separate process using only the reconstructed package.
        for tag,args in (
            ('cli',['Which planet is known as the Red Planet?', '--options','Mars','Venus','Earth','Saturn']),
            ('generate',['Finish in one sentence: Stars shine because', '--tokens','24'])
        ):
            try:
                demo=subprocess.run([sys.executable,'-m','bitloom_cli.cli','infer',str(client),
                    *args,'--profile',str(profile_path)],text=True,capture_output=True,timeout=600,
                    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'))
                write(tag+'.json',dict(exit_code=demo.returncode,stdout=demo.stdout,stderr=demo.stderr[-1200:]))
            except Exception:
                write(tag+'.json',dict(exit_code=-1,stdout='',stderr=traceback.format_exc()))
        pack()
        src,net,tok=model.original()
        assert codec.digest(src/'model.safetensors')==cli.read('baseline.json')['info']['source_sha256']
        net.to('cuda').eval().requires_grad_(False)
        net.tie_weights()
        data,hashes=holdout.prepare()
        assert hashes==json.loads((HERE/'hashes.json').read_bytes())
        write('dataset_hashes.json',hashes)
        write('sample.json',dict(arc=[[k,holdout.sha(q),g] for k,q,o,g in data['arc']],
              wiki=[holdout.sha(t) for t in data['wiki']]))
        results=[evaluate(net,tok,data,'cuda','reference',None,counts[8])]
        del net
        gc.collect()
        torch.cuda.empty_cache()
        _,_,C,M,T,device,dtype=model.libs()
        tok=T.from_file(str(client/'tokenizer.json'))
        net=model.create_model(C.from_dict(json.loads((client/'config.json').read_bytes())),M,torch,dtype)
        model.fill(net,client,3,torch)
        net.to(device).eval().requires_grad_(False)
        net.tie_weights()
        results.append(evaluate(net,tok,data,device,'base',counts[3],counts[8]))
        try:
            off=client/'offset.bin' if 'offset.bin' in profile['corrections'] else None
            with correction.applied(net,client/'adapter.npz'):
                results.append(evaluate(net,tok,data,device,'frozen',profile['expected_bytes'],counts[8],off))
        except Exception:
            (OUT/'adapter_error.txt').write_text(traceback.format_exc())
            raise
        with (OUT/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


if __name__=='__main__':
    OUT.mkdir(exist_ok=False)
    try:
        main(Path(sys.argv[1]))
    except Exception:
        (OUT/'error.txt').write_text(traceback.format_exc())
        raise
    finally:
        pack()
