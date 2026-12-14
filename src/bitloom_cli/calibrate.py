"""Opt-in CPU publisher for four-bit packages with priority refinements."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from . import priority, sfcodec as codec
from .progressive import Bitloom, DEFAULT, _config
from .delivery import publish


def mask_for(scores, fraction):
    scores=np.asarray(scores)
    if scores.ndim!=1 or not np.isfinite(scores).all() or not 0<fraction<1:
        raise ValueError('Expected finite scores and a fraction between zero and one')
    k=int(len(scores)*fraction)
    if not k:raise ValueError('Too few groups for this fraction')
    threshold=np.partition(scores,len(scores)-k)[len(scores)-k]
    mask=scores>threshold
    mask[np.flatnonzero(scores==threshold)[:k-int(mask.sum())]]=True
    return mask


def _capture(net,tok,examples):
    import torch
    stats={}
    def hook(name):
        def read(layer,args):
            x=args[0].reshape(-1,args[0].shape[-1])
            stats[name]=stats.get(name,0)+x.square().sum(0).numpy()
        return read
    handles=[]
    try:
        for n,m in net.model.named_modules():
            if isinstance(m,torch.nn.Linear):
                handles.append(m.register_forward_pre_hook(hook('model.'+n+'.weight')))
        for line in examples:
            x=tok(line,add_special_tokens=False,return_tensors='pt').input_ids
            if x.shape[1]<1 or x.shape[1]>min(2048,net.config.max_position_embeddings):
                raise ValueError('Calibration line outside supported context')
            net.model(input_ids=x,use_cache=False)
    finally:
        for handle in handles:handle.remove()
    if not stats:raise ValueError('No activation measurements')
    return stats


def convert_priority(source,registry,name,calibration,*,fraction=.25,cache_dir=DEFAULT,refit_scales=False):
    """The original checkpoint and calibration text stay on the publisher."""
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    src=Path(source).expanduser()
    if not src.is_dir():raise ValueError('Use a local safetensors directory')
    if not 0<fraction<1:raise ValueError('Invalid fraction')
    cfg=_config(src)
    if cfg.model_type=='gpt_neox':
        raise ValueError('GPT-NeoX supports uniform conversion only')
    lines=[s.strip() for s in Path(calibration).read_text(encoding='utf8').splitlines() if s.strip()]
    if not lines:raise ValueError('Provide one calibration example per line')
    folder=Bitloom.prepare(src,cache_dir=cache_dir)
    if codec.read_index(folder)['format']!='sf-nested-v1':
        raise ValueError('Priority calibration requires all widths divisible by 64')
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True,trust_remote_code=False)
    with torch.inference_mode():
        net=AutoModelForCausalLM.from_pretrained(src,config=cfg,local_files_only=True,
            trust_remote_code=False,use_safetensors=True,dtype=torch.float32).eval()
        energy=_capture(net,tok,lines)
        weights={n:p.detach().numpy() for n,p in net.named_parameters()}
        scores=np.concatenate([v for _,_,v in priority.benefits(folder,weights,energy)])
        mask=mask_for(scores,fraction)
        del scores
    with TemporaryDirectory() as tmp:
        out=Path(tmp)/'package'
        nested=folder
        if refit_scales:
            from .refit import refit
            nested=Path(tmp)/'nested'
            refit(folder,nested,weights,energy,mask)
        del weights,energy,net
        sizes=priority.schedule(nested,out,mask)
        pin=publish(out,registry,name)
    return dict(pin=pin,refit_scales=refit_scales,format=priority.FORMAT,origin=codec.digest(folder/codec.INDEX),
        calibration_sha256=hashlib.sha256(json.dumps(lines,ensure_ascii=False).encode()).hexdigest(),
        mask_sha256=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest(),
        examples=len(lines),groups=len(mask),selected=int(mask.sum()),origin_bytes=sizes)
