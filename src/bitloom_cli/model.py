"""Dense FP32 Qwen receiver and pinned source loader."""
import os
import json
from pathlib import Path
import numpy as np
from .sfcodec import unpack

REPO = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
def libs():
    import torch
    import transformers
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from tokenizers import Tokenizer
    torch.manual_seed(42)
    torch.set_num_threads(max(1,min(4,os.cpu_count() or 1)))
    device = "cuda" if torch.cuda.is_available() and os.getenv("SF_CPU") != "1" else "cpu"
    # Start from FP32 during loading. Upcasting already-overflowed logits is too late.
    dtype = torch.float32
    torch.set_float32_matmul_precision("highest")
    print("Evaluation:", device, dtype, "torch",torch.__version__,"transformers",
          transformers.__version__, flush=True)
    return torch,transformers,Qwen2Config,Qwen2ForCausalLM,Tokenizer,device,dtype


def create_model(cfg, cls, torch, dtype):
    # Construct independently of the publisher checkpoint.
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        cfg._attn_implementation = "eager"
        model = cls(cfg)
    finally:
        torch.set_default_dtype(old)
    model.tie_weights()
    return model.to(dtype=dtype).eval()


def fill(model, root, bits, torch, *, require_tied=True):
    params = dict(model.named_parameters())
    done = {k:0 for k in params}
    with torch.no_grad():
        for name, shape, start, a in unpack(root,bits):
            if name not in params or tuple(params[name].shape) != shape:
                raise RuntimeError("Mismatch for "+name)
            if not np.isfinite(a).all():
                raise FloatingPointError(name)
            if start is None:
                if done[name]:
                    raise ValueError("Duplicate parameter")
                params[name].copy_(torch.from_numpy(a))
                done[name] = a.size
            else:
                if done[name] != start*shape[1]:
                    raise ValueError("Missing or duplicate row")
                params[name][start:start+len(a)].copy_(torch.from_numpy(a))
                done[name] += a.size
    if not all(done[k] == p.numel() for k,p in params.items()):
        raise RuntimeError("Some parameters were not fully restored")
    if require_tied and model.get_input_embeddings().weight.data_ptr()!=model.get_output_embeddings().weight.data_ptr():
        raise RuntimeError("Input/output embeddings must remain tied")


def prompt(text):
    return ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n"+text+"<|im_end|>\n<|im_start|>assistant\n")


def check_source(model,torch):
    # Scan in bounded chunks. Checking the giant embedding all at once costs extra RAM.
    with torch.no_grad():
        for name, param in model.named_parameters():
            for piece in param.detach().reshape(-1).split(4*1024*1024):
                if not bool(torch.isfinite(piece).all()):
                    raise FloatingPointError(f"Non-finite checkpoint weights in {name}. Verify the snapshot.")


def original(source=None):
    torch,tf,C,M,T,device,dtype = libs()
    if source:
        src = Path(source).resolve()
    else:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        files=["config.json","model.safetensors","tokenizer.json","tokenizer_config.json","LICENSE"]
        try:
            cached = Path(snapshot_download(repo_id=REPO,revision=REV,local_files_only=True))
        except (LocalEntryNotFoundError,OSError,ValueError):
            cached = None
        if cached is not None and all((cached/n).is_file() for n in files):
            src = cached
            print("Using cached Qwen checkpoint",flush=True)
        else:
            src = Path(snapshot_download(repo_id=REPO,revision=REV,allow_patterns=files,max_workers=2))
    config = json.loads((src/"config.json").read_text())
    if (config.get("model_type"),config["hidden_size"],config["num_hidden_layers"],
        config["vocab_size"],config.get("tie_word_embeddings"))!=("qwen2",1536,28,151936,True):
        raise ValueError("Use the original Qwen2.5-1.5B-Instruct checkpoint")
    tok = T.from_file(str(src/"tokenizer.json"))
    print("Loading original checkpoint for publisher evaluation",flush=True)
    dtype_kw = {"dtype" if int(tf.__version__.split(".")[0])>=5 else "torch_dtype": dtype}
    model = M.from_pretrained(str(src),local_files_only=True,use_safetensors=True,
                              attn_implementation="eager",**dtype_kw).eval()
    model.tie_weights()
    if sum(p.numel() for p in model.parameters()) != 1543714304:
        raise ValueError("Unexpected Qwen parameter count or untied embedding")
    check_source(model,torch)
    return src,model,tok
