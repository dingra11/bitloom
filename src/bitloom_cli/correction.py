"""Q/V low-rank correction for the Bitloom Qwen receiver."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def offset(path=None):
    if path is None:
        return np.zeros(4, dtype='<f4')
    raw = Path(path).read_bytes()
    if len(raw) != 16:
        raise ValueError("Expected exactly four float32 offsets")
    vec = np.frombuffer(raw, dtype='<f4')
    if not np.isfinite(vec).all():
        raise ValueError("Invalid offset values")
    return vec


def factors(path):
    """Validate the full adapter before modifying any model."""
    arrays = {}
    rank = None
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != 112:
            raise ValueError("Expected 56 Q/V matrix pairs")
        for i in range(28):
            for proj, width in [('q', 1536), ('v', 256)]:
                key = f'model.layers.{i}.self_attn.{proj}_proj'
                a, b = data[key + '.A'], data[key + '.B']
                if a.ndim != 2 or b.ndim != 2:
                    raise ValueError(key)
                if rank is None:
                    rank = a.shape[0]
                if rank not in (2, 4, 6) or a.shape != (rank, 1536) or b.shape != (width, rank):
                    raise ValueError("Incorrect factor dimensions for " + key)
                if any(x.dtype != np.dtype('<f2') or not np.isfinite(x).all() for x in (a,b)):
                    raise ValueError("Invalid factors for " + key)
                arrays[key] = a, b
    return arrays


@contextmanager
def applied(net, path):
    """Attach one adapter and remove it even if inference fails."""
    import torch
    from torch.nn.functional import linear

    handles = []
    try:
        for key, pair in factors(path).items():
            layer = net.get_submodule(key)
            a, b = [torch.from_numpy(x).to(layer.weight) for x in pair]
            def apply(module, args, result, a=a, b=b):
                return result + linear(linear(args[0], a), b)
            handles.append(layer.register_forward_hook(apply))
        yield
    finally:
        for handle in handles:
            handle.remove()
