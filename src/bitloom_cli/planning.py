"""Conservative planning for a new CPU receiver. No model downloads or inference."""
import hashlib, json, os, platform, shutil, sys
from pathlib import Path
from .delivery import TIERS
from . import sfcodec as codec

def device_key():
    """Only reuse an explicit owner profile in the measured environment."""
    import torch, transformers
    from importlib.metadata import version
    from . import packed
    cpu=platform.processor()
    if sys.platform=='linux' and Path('/proc/cpuinfo').exists():
        cpu=next((s.split(':',1)[-1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                  if s.startswith('model name')),cpu)
    data=dict(os=platform.system(),release=platform.release(),machine=platform.machine(),
              cpu=cpu,torch=str(torch.__version__),threads=torch.get_num_threads(),
              package=version('bitloom-cli'),transformers=transformers.__version__,
              backend='packed-cpu',native=codec.digest(Path(packed.__file__).with_name('kernel.cpp')),
              scalar=os.environ.get('BITLOOM_SCALAR')=='1')
    return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

def positive(x):
    return type(x) is int and x>0

def plan(store,profiles,*,ram,disk,download,prompt,tokens,device=None,minimum=4):
    """Require owner-approved quality and at least two matching RSS trials.

    Select the lowest-cold-payload eligible tier. Reserve 25% RAM headroom.
    Profiles are trusted inputs. This is a dry run, not an execution limit.
    """
    if not all(positive(x) for x in (ram,disk,prompt,tokens)) or type(download)!=int or download<0:
        raise ValueError('Invalid limits')
    if minimum not in TIERS:raise ValueError('Invalid tier')
    expected=device if device is not None else device_key()
    disk=min(disk,shutil.disk_usage(store.root).free)
    report=[]
    for bits in TIERS:
        reasons=[]
        if bits<minimum:reasons.append('below minimum')
        matches=[p for p in profiles if p.get('pin')==store.pin and p.get('bits')==bits and
                 p.get('device')==expected and p.get('mode')=='generate' and p.get('batch')==1
                 and p.get('kv_cache') is True and p.get('prompt')==prompt and p.get('tokens')==tokens]
        peak=None
        if len(matches)!=1:
            reasons.append('missing or ambiguous profile')
        else:
            p=matches[0]
            rss=p.get('peak_rss_bytes')
            if not isinstance(rss,list) or len(rss)<2 or not all(map(positive,rss)):
                reasons.append('need repeated RSS measurements')
            else:
                peak=(max(rss)*5+3)//4
                if peak>ram:reasons.append('RAM')
            if p.get('quality_pass') is not True or not p.get('quality_evidence'):
                reasons.append('quality not approved')
        delta=store.estimate(bits)
        if delta>download:reasons.append('download')
        if store.offline and delta>store.meta_bytes:reasons.append('offline cache miss')
        assembly=0
        for name,e in store.files.items():
            f=store.folder/name
            if e['tier']<=bits and (not f.is_file() or codec.digest(f)!=e['sha256']):
                assembly+=sum(n for h,n in e['parts'])
        space=delta-store.meta_bytes+assembly
        if space>disk:reasons.append('disk')
        report.append(dict(bits=bits,ram=peak,download=delta,disk=space,reasons=reasons))
    selected=next((r['bits'] for r in report if not r['reasons']),None)
    return dict(pin=store.pin,device=expected,selected=selected,tiers=report)

def compare_versions(old,new,bits):
    """Assume a verified old tier, count unique bytes and the new index."""
    if old.root!=new.root:raise ValueError('Requires one shared cache')
    src=old.parts(bits)
    dst=new.parts(bits)
    if any(not old.valid(h) for h in src):raise ValueError('Old cache incomplete')
    for h in src.keys()&dst.keys():
        if src[h]!=dst[h]:raise ValueError('Inconsistent blob size')
    common=sum(n for h,n in dst.items() if h in src)
    cold=sum(dst.values())+(new.folder/'index.blm').stat().st_size
    needed=new.estimate(bits)
    return dict(old=old.pin,new=new.pin,bits=bits,cold=cold,shared=common,
                required=needed,avoided=cold-needed,mode='reuse' if needed<cold else 'fresh')
