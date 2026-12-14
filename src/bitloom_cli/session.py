"""Opt-in packed session. Switch weights only between requests."""
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from .delivery import Store, TIERS
from .progressive import Bitloom, DEFAULT

class PackedSession(Bitloom):
    def __init__(self, registry, pin, bits=4, *, cache_dir=DEFAULT/'blm', offline=False, budget=None):
        self.store=Store(registry,pin,cache_dir,offline,budget=budget)
        self.cache=self.store.folder
        self.pin=pin
        self._lock=RLock()
        self._io=RLock()
        self.bits=0
        self._net=None
        self.upgrade(bits,budget=budget)

    def _load(self):
        from .packed import load
        self._net,self._tok,self._eos=load(self.cache,self.bits)

    def generate(self,*args,**kwargs):
        with self._lock:
            return super().generate(*args,**kwargs)

    def upgrade(self,bits,*,budget=None):
        with self._io:
            if bits<self.bits:raise ValueError('Use a fresh session for rollback')
            stats=self.store.pull(bits,budget)
            with self._lock:
                if bits!=self.bits and self._net is not None:
                    # Validate new weights before dropping the last good model.
                    import torch
                    from .packed import load
                    net,tok,eos=load(self.cache,bits)
                    with torch.inference_mode():
                        logits=net(input_ids=torch.zeros((1,1),dtype=torch.long),use_cache=False).logits
                        if not torch.isfinite(logits).all():raise FloatingPointError("Invalid tier logits")
                    self._net,self._tok,self._eos=net,tok,eos
                self.bits,self._stats=bits,stats
        return self

    def prefetch(self,bits,*,budget=None):
        pool=ThreadPoolExecutor(1)
        task=pool.submit(self.upgrade,bits,budget=budget)
        pool.shutdown(wait=False)
        return task

    def download_stats(self):
        return self._stats.copy()

    def select(self,profiles,memory,download,minimum=4):
        """Profiles must be measured for this model, backend, hardware and context."""
        with self._io:
            for b in reversed(TIERS):
                if b>=max(self.bits,minimum) and b in profiles and 0<profiles[b]<=memory and self.store.estimate(b)<=download:
                    return b
        raise ValueError('No profiled tier fits')
