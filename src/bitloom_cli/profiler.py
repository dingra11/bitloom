"""Measure cached packed CPU generation in fresh subprocesses on Linux/macOS."""
import json
from pathlib import Path
import subprocess
import sys
import time

from .delivery import Store, TIERS
from .planning import device_key, positive


def trial(pin, cache, bits, prompt, tokens):
    import resource
    import torch
    from .packed import load
    if sys.platform not in ('linux','darwin'):
        raise ValueError('Unsupported RSS units')
    store = Store('',pin,cache,offline=True)
    start = time.perf_counter()
    store.pull(bits,budget=0)
    net,tok,_ = load(store.folder,bits)
    loaded = time.perf_counter()
    if prompt + tokens > net.config.max_position_embeddings:
        raise ValueError('Context overflow')
    # A deterministic shape probe. Continue through EOS to actually reach the declared length.
    ids = tok.encode(' A small boat sailed along the river.',add_special_tokens=False)
    if not ids:
        raise ValueError('Empty probe')
    x = torch.tensor([(ids*(1+prompt//len(ids)))[:prompt]])
    kv = None
    output, times = [], []
    begin = time.perf_counter()
    with torch.inference_mode():
        for _ in range(tokens):
            response = net(input_ids=x, past_key_values=kv, use_cache=True)
            kv = response.past_key_values
            if kv is None or not torch.isfinite(response.logits[:,-1]).all():
                raise ValueError('Invalid cache or logits')
            x = response.logits[:,-1].argmax(-1,keepdim=True)
            output.append(x.item())
            times.append(time.perf_counter()-begin)
            del response
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform=='darwin' else 1024)
    return dict(pin=pin, device=device_key(), bits=bits, prompt=prompt, tokens=tokens,
                load_s=loaded-start,peak_rss_bytes=peak,first_token_s=times[0],times=times,
                token_ids=output,decode_tps=(tokens-1)/(times[-1]-times[0]) if tokens>1 else None)


def aggregate(rows):
    if len(rows)<2:
        raise ValueError('Require separate measurements')
    keys=('pin','device','bits','prompt','tokens')
    ref={k:rows[0][k] for k in keys}
    for row in rows:
        if (any(row[k]!=v for k,v in ref.items()) or not positive(row['peak_rss_bytes']) or
            len(row['token_ids'])!=ref['tokens'] or row['token_ids']!=rows[0]['token_ids']):
            raise ValueError('Inconsistent trials')
    return dict(**ref,mode='generate',batch=1,kv_cache=True,
                peak_rss_bytes=[r['peak_rss_bytes'] for r in rows],
                quality_pass=False,quality_evidence=None,trials=rows)


def profile(pin,cache,bits,prompt,tokens,repeats=2):
    if (bits not in TIERS or not positive(prompt) or not positive(tokens)
        or not positive(repeats) or not 2<=repeats<=10):
        raise ValueError('Invalid profile shape or repeat count')
    args=[sys.executable,'-m','bitloom_cli.profiler',pin,str(Path(cache).resolve()),
          str(bits),str(prompt),str(tokens)]
    return aggregate([json.loads(subprocess.check_output(args,text=True)) for _ in range(repeats)])


if __name__=='__main__':
    print(json.dumps(trial(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:])),allow_nan=False))
