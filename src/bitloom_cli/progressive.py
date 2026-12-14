"""Preview CPU inference. Imports model dependencies only when requested."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from . import sfcodec as codec
from .model import fill

FAMILIES = ("qwen2", "qwen3", "llama", "mistral", "gpt_neox")
DEFAULT = Path.home() / ".cache" / "bitloom" / "preview1"


def _config(source):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
    if cfg.model_type not in FAMILIES or getattr(cfg, "quantization_config", None):
        raise ValueError("Expected a dense Qwen2, Qwen3, Llama, Mistral or GPT-NeoX checkpoint")
    return cfg


def _build(source, dest):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = _config(source)
    tok = AutoTokenizer.from_pretrained(str(source), local_files_only=True, trust_remote_code=False)
    if not tok.is_fast:
        raise ValueError("A fast tokenizer is required")
    from .streaming import tensors
    generation = source / "generation_config.json"
    eos = json.loads(generation.read_bytes()).get("eos_token_id", cfg.eos_token_id) if generation.exists() else cfg.eos_token_id
    with TemporaryDirectory() as d:
        tok.save_pretrained(d)
        assets = {n: (Path(d)/n).read_bytes() for n in ("tokenizer.json", "tokenizer_config.json")}
    assets["config.json"] = (source/"config.json").read_bytes()
    if (source/"LICENSE").is_file():
        assets["LICENSE"] = (source/"LICENSE").read_bytes()
    info = dict(engine="bitloom-preview1", architecture=cfg.model_type,
                chat=tok.chat_template, eos=eos)
    codec.pack(dest, tensors(source,cfg), assets, info, pad=True)
    codec.verify(dest, 8)


def _tier(bits):
    if type(bits) is not int or bits not in codec.STAGES:
        raise ValueError("Choose 3, 4 or 8 bits")


class Bitloom:
    """One progressive CPU receiver. Use one process per cache."""
    @staticmethod
    def plan(repo, **kwargs):
        from .direct import plan
        return plan(repo, **kwargs)

    @staticmethod
    def load(repo, **kwargs):
        from .direct import load
        return load(repo, **kwargs)

    @staticmethod
    def open(path, *, sha256):
        from .direct import offline
        return offline(path, sha256=sha256)

    @staticmethod
    def prepare(source, *, revision="main", cache_dir=DEFAULT):
        """Publisher step. Retrieves the full checkpoint once if not local."""
        src = Path(source).expanduser()
        if not src.is_dir():
            from huggingface_hub import snapshot_download
            src = Path(snapshot_download(str(source), revision=revision,
                allow_patterns=["config.json","generation_config.json","tokenizer*.json",
                                "model*.safetensors","model.safetensors.index.json",
                                "special_tokens_map.json","chat_template.jinja","LICENSE"]))
        files = sorted(p for p in src.iterdir() if p.is_file() and p.name.endswith(
            (".json",".safetensors",".jinja","LICENSE")))
        key = hashlib.sha256(json.dumps([(p.name,codec.digest(p)) for p in files]).encode()).hexdigest()
        parent = Path(cache_dir).expanduser()/"origins"
        parent.mkdir(parents=True, exist_ok=True)
        dest = parent/key
        if not dest.exists():
            with TemporaryDirectory(dir=parent) as tmp:
                folder = Path(tmp)/"data"
                _build(src, folder)
                folder.rename(dest)
        codec.verify(dest,8)
        return dest

    @classmethod
    def from_pretrained(cls, source, bits=3, *, revision="main", cache_dir=DEFAULT):
        _tier(bits)
        src = Path(source).expanduser()
        if not (src/codec.INDEX).is_file():
            src = cls.prepare(source, revision=revision, cache_dir=cache_dir)
        return cls(src, codec.digest(src/codec.INDEX), bits, cache_dir)

    @classmethod
    def from_url(cls, url, *, manifest_sha256, bits=3, cache_dir=DEFAULT):
        return cls(str(url), manifest_sha256, bits, cache_dir)

    def __init__(self, origin, pin, bits, cache_dir):
        import re
        if not isinstance(pin, str) or not re.fullmatch("[0-9a-f]{64}",pin):
            raise ValueError("Provide a trusted SHA-256 digest")
        self.origin, self.pin = origin, pin
        self.cache = Path(cache_dir).expanduser()/"receivers"/pin
        self.bits = 0
        self._net = None
        self.upgrade(bits)

    def upgrade(self, bits):
        _tier(bits)
        if bits < self.bits:
            raise ValueError("Use a new receiver to select a lower tier")
        if isinstance(self.origin, Path):
            with codec.local_publisher(self.origin) as url:
                result = codec.fetch(url,self.cache,bits,self.pin)
        else:
            result = codec.fetch(self.origin,self.cache,bits,self.pin)
        if bits != self.bits:
            self._net = None
        self.bits, self._stats = bits, result
        return self

    def download_stats(self):
        return dict(self._stats, added=list(self._stats["added"]))

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if codec.digest(self.cache/codec.INDEX) != self.pin:
            raise ValueError("Changed manifest")
        info = codec.verify(self.cache,self.bits)["info"]
        if info.get("engine") != "bitloom-preview1":
            raise ValueError("Use a preview package prepared by Bitloom.prepare")
        cfg = _config(self.cache)
        tok = AutoTokenizer.from_pretrained(str(self.cache), local_files_only=True, trust_remote_code=False)
        tok.chat_template = info.get("chat")
        net = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32, trust_remote_code=False)
        net.tie_weights()
        fill(net,self.cache,self.bits,torch,require_tied=cfg.tie_word_embeddings)
        self._tok, self._eos = tok, info.get("eos")
        self._net = net.eval().requires_grad_(False)

    def generate(self, prompt, max_new_tokens=48, *, chat=None):
        import torch
        if not isinstance(prompt,str) or not prompt.strip() or max_new_tokens < 1:
            raise ValueError("Provide a prompt and a positive token limit")
        if self._net is None:
            self._load()
        tok = self._tok
        if chat is None:
            chat = bool(tok.chat_template)
        if chat:
            prompt = tok.apply_chat_template([dict(role="user",content=prompt)],
                                             tokenize=False,add_generation_prompt=True)
        x = tok(prompt,add_special_tokens=not chat,return_tensors="pt")
        eos = self._eos if self._eos is not None else tok.eos_token_id
        pad = tok.pad_token_id
        if pad is None:
            pad = eos[0] if isinstance(eos,list) else eos
        with torch.inference_mode():
            y = self._net.generate(input_ids=x.input_ids,attention_mask=x.attention_mask,
                do_sample=False,max_new_tokens=max_new_tokens,pad_token_id=pad,eos_token_id=eos)
        return tok.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True)
