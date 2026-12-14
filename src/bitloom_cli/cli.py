"""CLI for trusted local packages and private versioned origins."""
import argparse
from contextlib import nullcontext, redirect_stdout
import sys
import json
from pathlib import Path
import tempfile
import numpy as np

from . import adaptive, correction, model, sfcodec as codec

HERE = Path(__file__).parent
BASE_HASH = '8524ff60604366f0b48c95c709d6b8df05784c7873ef1d0bfe63b593b98e70e9'


def read(name):
    return json.loads((HERE / name).read_bytes())


def build(target, source):
    info = read('baseline.json')['info']
    src, net, _ = model.original(source)
    if codec.digest(src/'model.safetensors') != info['source_sha256']:
        raise ValueError('Checkpoint SHA-256 mismatch')
    weights = {k:v.detach().cpu().numpy() for k,v in net.named_parameters()}
    assets = {name:(src/name).read_bytes() for name in
              ('config.json','tokenizer.json','tokenizer_config.json','LICENSE')}
    plan = read('layers.json')
    plan['plan']['model.layers.1.mlp.up_proj.weight'][0] = False
    emb = 'model.embed_tokens.weight'
    mask = np.unpackbits(np.frombuffer(bytes.fromhex(plan['mask_hex']), 'u1'))
    counts, _ = adaptive.pack2(target,weights,assets,info,{},locked=plan['plan'],
                               masks={emb:mask[:len(weights[emb])].astype(bool)})
    codec.verify(target,8)
    if codec.digest(target/'base.sf3') != BASE_HASH:
        raise ValueError('Unexpected base. Do not use with the frozen adapter.')
    return dict(bytes=counts, manifest_sha256=codec.digest(target/codec.INDEX))


def infer(args):
    if getattr(args,'profile',None):
        if args.adapter or args.offset or args.bits != 3:
            raise ValueError('Use the profile alone on the three-bit base')
        profile = json.loads(args.profile.read_bytes())
        codec.verify_profile(args.folder,profile)
        args.adapter = args.folder/'adapter.npz'
        if args.options and 'offset.bin' in profile['corrections']:
            args.offset = args.folder/'offset.bin'

    path = args.folder
    meta = codec.verify(path,args.bits)
    if meta['info'].get('revision') != model.REV:
        raise ValueError('Wrong source revision')
    if args.adapter or args.offset:
        if args.bits != 3 or codec.digest(path/'base.sf3') != BASE_HASH:
            raise ValueError('Corrections require the pinned three-bit base')
    if args.offset and not args.options:
        raise ValueError('Offsets only apply to four-option questions')
    torch, _, C, M, Tok, device, dtype = model.libs()
    tok = Tok.from_file(str(path/'tokenizer.json'))
    cfg = C.from_dict(json.loads((path/'config.json').read_bytes()))
    net = model.create_model(cfg,M,torch,dtype)
    model.fill(net,path,args.bits,torch)
    net.to(device).eval().requires_grad_(False)
    text = args.prompt
    if args.options:
        text += '\n' + '\n'.join(k+'. '+s for k,s in zip('ABCD',args.options))
        text += '\nReply with just one letter: A, B, C or D.'
    tokens = tok.encode(model.prompt(text), add_special_tokens=False).ids
    x = torch.tensor([tokens], device=device)
    with torch.inference_mode(), (correction.applied(net,args.adapter) if args.adapter else nullcontext()):
        if args.options:
            ids = [tok.encode(k,add_special_tokens=False).ids[0] for k in 'ABCD']
            h = net.model(input_ids=x,use_cache=False).last_hidden_state[0,-1]
            logits = torch.nn.functional.linear(h, net.get_output_embeddings().weight[ids])
            values = logits.cpu().numpy() + correction.offset(args.offset)
            if not np.isfinite(values).all():
                raise FloatingPointError('Invalid scores')
            return dict(answer='ABCD'[values.argmax()], logits=values.tolist())
        y = net.generate(input_ids=x,attention_mask=torch.ones_like(x),
                         do_sample=False,max_new_tokens=args.tokens,pad_token_id=cfg.eos_token_id)
        return dict(response=tok.decode(y[0,len(tokens):].tolist(),skip_special_tokens=True))


def demo():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d)/'origin', Path(d)/'cache'
        x = np.random.default_rng(42).normal(size=(1025,512)).astype('f4')
        codec.pack(src,[('x',x)],{},dict(example=True))
        records = []
        with codec.local_publisher(src) as url:
            for bits in codec.STAGES:
                result = codec.fetch(url,dst,bits)
                y = np.concatenate([block for _,_,_,block in codec.unpack(dst,bits)])
                result['rmse'] = float(np.sqrt(((x-y)**2).mean()))
                result['repeat_bytes'] = codec.fetch(url,dst,bits)['delta_bytes']
                records.append(result)
        return dict(synthetic=True,stages=records)


def dispatch():
    parser = argparse.ArgumentParser(prog='bitloom',description='Use variants and prepare on the owner machine. Use plan, pull and ask on the receiver.')
    sub = parser.add_subparsers(dest='command',required=True)
    for cmd,help_text in [('direct','Download a public GGUF or plan a selection'),('variants','List public single or split GGUF choices'),('prepare','Build a private registry from one complete variant'),('plan','Estimate a staged pull'),('pull','Install from a trusted catalog'),('ask','Run local inference through Ollama'),('studio','Open the local browser interface')]:
        sub.add_parser(cmd,help=help_text)
    sub.add_parser('demo',help='Offline synthetic loopback test')
    for name in ('build','fetch','verify','infer'):
        p = sub.add_parser(name)
        p.add_argument('folder',type=Path)
        if name=='build':
            p.add_argument('--source',type=Path)
        else:
            p.add_argument('--bits',choices=codec.STAGES,type=int,default=3)
        if name in ('fetch','infer','verify'):
            p.add_argument('--profile',type=Path,help='Trusted frozen profile JSON for tier 3')
        if name=='fetch':
            p.add_argument('url')
            p.add_argument('--manifest-sha256',required=True)
        if name=='infer':
            p.add_argument('prompt')
            p.add_argument('--options',nargs=4)
            p.add_argument('--tokens',default=48,type=int)
            p.add_argument('--adapter',type=Path)
            p.add_argument('--offset',type=Path)
    args = parser.parse_args()
    if args.command=='demo':
        result = demo()
    elif args.command=='build':
        result = build(args.folder,args.source)
    elif args.command=='fetch':
        result = codec.fetch(args.url,args.folder,args.bits,expected_hash=args.manifest_sha256,
                             profile=json.loads(args.profile.read_bytes()) if args.profile else None)
    elif args.command=='verify':
        codec.verify(args.folder,args.bits)
        counts = codec.sizes(args.folder)
        if args.profile:
            if args.bits != 3:
                raise ValueError("Profiles require tier 3")
            profile = json.loads(args.profile.read_bytes())
            codec.verify_profile(args.folder,profile)
            counts[3] += sum(x['bytes'] for x in profile['corrections'].values())
        result = dict(verified=args.bits,sizes=counts)
    else:
        result = infer(args)
    return result


def main():
    if sys.argv[1:2]==['direct']:
        from .direct import main as direct_main
        return direct_main(sys.argv[2:])
    if sys.argv[1:2]==['studio']:
        from .studio import main as studio_main
        del sys.argv[1]
        return studio_main()
    if len(sys.argv)>1 and sys.argv[1] in ('variants','prepare','plan','pull','ask'):
        from .client import command
        return command(sys.argv[1:])
    # Keep progress and framework diagnostics out of the machine-readable result.
    with redirect_stdout(sys.stderr):
        result = dispatch()
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
