"""Validate tensor headers against a meta model, then stream rows into the codec."""
import json
import math
import re
from pathlib import Path
from safetensors import safe_open
import torch
from transformers import AutoModelForCausalLM


def _unique(items):
    result = {}
    for name, value in items:
        if name in result:
            raise ValueError("Duplicate index entry: " + name)
        result[name] = value
    return result


def _legacy_buffer(file, name, cfg):
    """Only discard verified redundant, config-derived early GPT-NeoX buffers."""
    if cfg is None or cfg.model_type != 'gpt_neox':
        return False
    match = re.fullmatch(r'gpt_neox\.layers\.(0|[1-9][0-9]*)\.attention\.(bias|masked_bias|rotary_emb\.inv_freq)', name)
    if not match:
        return False
    if int(match[1]) >= cfg.num_hidden_layers:
        raise ValueError('Invalid buffer layer')
    view = file.get_slice(name)
    shape, kind = tuple(view.get_shape()), match[2]
    if kind == 'bias':
        n = cfg.max_position_embeddings
        if shape != (1,1,n,n) or view.get_dtype() not in ('U8','BOOL') or not 0<n<=32768:
            raise ValueError('Invalid causal mask header')
        col = torch.arange(n)
        for i in range(0,n,128):
            want = col <= torch.arange(i,min(i+128,n))[:,None]
            if not torch.equal(view[:,:,i:i+128,:][0,0],want):
                raise ValueError('Unexpected causal mask')
    elif kind == 'masked_bias':
        if shape != () or view.get_dtype() not in ('F16','F32','BF16') or file.get_tensor(name).item()!=-math.inf:
            raise ValueError('Unexpected masked bias')
    else:
        dim = int(cfg.hidden_size//cfg.num_attention_heads*cfg.partial_rotary_factor)
        if (shape != ((dim+1)//2,) or view.get_dtype() not in ('F16','F32','BF16')
            or getattr(cfg,'rope_scaling',None) or not 0<dim<=65536):
            raise ValueError('Unexpected rotary buffer shape')
        values = file.get_tensor(name)
        expected = (1./(cfg.rope_theta**(torch.arange(0,dim,2).float()/dim))).to(values.dtype)
        if not torch.equal(values,expected):
            raise ValueError('Unexpected rotary buffer')
    return True


def inventory(src, cfg=None):
    index = src / "model.safetensors.index.json"
    if index.exists():
        expected = json.loads(index.read_bytes(), object_pairs_hook=_unique)["weight_map"]
        shards = sorted(set(expected.values()))
    else:
        expected, shards = None, ["model.safetensors"]
    entries = {}
    seen = set()
    for shard in shards:
        if Path(shard).name != shard or not shard.endswith(".safetensors") or '\\' in shard:
            raise ValueError("Invalid shard name")
        with safe_open(src / shard, framework="pt", device="cpu") as file:
            for name in file.keys():
                if name in seen or (expected is not None and expected.get(name) != shard):
                    raise ValueError("Unexpected tensor in shard: " + name)
                seen.add(name)
                if _legacy_buffer(file, name, cfg):
                    continue
                t = file.get_slice(name)
                shape = tuple(t.get_shape())
                if t.get_dtype() not in {"F32","F16","BF16"} or len(shape) not in (1,2) or min(shape)<1:
                    raise ValueError("Unsupported tensor: " + name)
                entries[name] = (src/shard, shape)
    if expected is not None and seen != expected.keys():
        raise ValueError("Incomplete checkpoint index")
    return entries


class Rows:
    """The codec asks for strided calibration rows and contiguous encoding tiles."""
    ndim = 2

    def __init__(self, view, shape):
        self.view = view
        self.shape = shape
        self.size = math.prod(shape)

    def __getitem__(self, sl):
        start, stop, step = sl.indices(self.shape[0])
        if step == 1:
            return self.view[start:stop].float().numpy()
        # safetensors may materialize a strided slice. Gather bounded chunks.
        rows = range(start, stop, step)
        return torch.cat([self.view[r:r+1] for r in rows]).float().numpy()


def _equal_alias(entries, left, right):
    """Accept explicitly repeated tied parameters only after raw byte equality."""
    lp, shape = entries[left]
    rp, other = entries[right]
    if shape != other:
        return False
    with safe_open(lp, framework="pt", device="cpu") as a, safe_open(
            rp, framework="pt", device="cpu") as b:
        x, y = a.get_slice(left), b.get_slice(right)
        if x.get_dtype() != y.get_dtype():
            return False
        step = min(512, max(1, (1<<19)//math.prod(shape[1:])))
        for start in range(0, shape[0], step):
            if not torch.equal(x[start:start+step].view(torch.uint8),
                               y[start:start+step].view(torch.uint8)):
                return False
    return True


def _canonical_entries(src, cfg):
    entries = inventory(src, cfg)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    model.tie_weights()
    canonical = dict(model.named_parameters())
    names = {id(p): n for n,p in canonical.items()}
    aliases = {n:names[id(p)] for n,p in model.named_parameters(remove_duplicate=False)}
    if set(model.state_dict()) != set(aliases):
        raise ValueError("Model has persistent buffers")
    sources = {}
    for name, (_,shape) in entries.items():
        if name not in aliases or shape != tuple(canonical[aliases[name]].shape):
            raise ValueError("Unexpected parameter or shape: " + name)
        key = aliases[name]
        if key in sources:
            if not _equal_alias(entries, sources[key], name):
                raise ValueError("Conflicting tied weight: " + name)
            continue
        sources[key] = name
    if sources.keys() != canonical.keys():
        raise ValueError("Missing tensors: " + str(sorted(canonical.keys()-sources.keys())[:3]))
    return {key: (sources[key], *entries[sources[key]]) for key in canonical}


def tensors(src, cfg):
    for key, (name, shard, shape) in _canonical_entries(src, cfg).items():
        with safe_open(shard, framework="pt", device="cpu") as file:
            if len(shape)==1:
                yield key, file.get_tensor(name).float().numpy()
            else:
                yield key, Rows(file.get_slice(name),shape)



def source_geometry(src, cfg):
    """Compute uniform encoded stream lengths without producing a package."""
    tensors_by_name = _canonical_entries(src, cfg)
    original_shards = sorted({shard for _, shard, _ in tensors_by_name.values()})
    # Include shards that contain only redundant tied weights or legacy buffers.
    index = src / 'model.safetensors.index.json'
    if index.is_file():
        original_shards = sorted({src / name for name in json.loads(index.read_bytes())['weight_map'].values()})
    base = fourth = middle = last = 0
    values = padded = 0
    for _, _, shape in tensors_by_name.values():
        actual = math.prod(shape)
        values += actual
        if len(shape) == 1:
            base += actual * 4
            continue
        rows, width = shape
        positions = rows * (width + (-width % 64))
        padded += positions - actual
        base += 32 + 2 * (positions // 64) + 3 * (positions // 8)
        fourth += 64 + positions // 8
        middle += 1024 + positions // 4
        last += positions // 4
    planes = {'base.sf3':base,'plus1.sf4':fourth,'mid.blm':middle,'low.blm':last}
    return dict(architecture=cfg.model_type, parameters=values, tensors=len(tensors_by_name),
                padded_values=padded, source_weight_file_bytes=sum(p.stat().st_size for p in original_shards),
                weight_stream_files=planes,
                cumulative_weight_stream_bytes={3:base,4:base+fourth,
                    6:base+fourth+middle,8:base+fourth+middle+last})
