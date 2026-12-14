"""python -m bitloom_cli.lab"""
import argparse,json
from pathlib import Path
from .delivery import Store, publish, TIERS
from . import Bitloom,PackedSession

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='action',required=True)
    prof=sub.add_parser('profile',help='Offline CPU shape probe in fresh processes')
    prof.add_argument('pin')
    prof.add_argument('--cache',type=Path,default=Path.home()/'.cache/bitloom/blm')
    prof.add_argument('--bits',type=int,choices=TIERS,required=True)
    prof.add_argument('--prompt',type=int,required=True)
    prof.add_argument('--tokens',type=int,required=True)
    prof.add_argument('--repeats',type=int,default=2)
    preflight=sub.add_parser('estimate-source',help='Uniform package weight-stream sizes from a local snapshot')
    preflight.add_argument('source',type=Path)
    pub=sub.add_parser('convert')
    pub.add_argument('source')
    pub.add_argument('registry')
    pub.add_argument('name')
    pub.add_argument('--calibration',type=Path,help='Experimental mixed tier, local source only')
    pub.add_argument('--refit-scales',action='store_true',help='Experimental group refit with calibration')
    pub.add_argument('--fraction',type=float,help='Proportion of six-bit groups at stage 4 (default .25)')
    for action in ['pull','run','inspect','plan','diff']:
        s=sub.add_parser(action)
        s.add_argument('registry')
        s.add_argument('pin')
        s.add_argument('--cache',type=Path,default=Path.home()/'.cache/bitloom/blm')
        s.add_argument('--bits',choices=TIERS,type=int,default=4)
        s.add_argument('--offline',action='store_true')
        s.add_argument('--signed',metavar=('RELEASE','PUBLIC_KEY','SIGNATURE'),nargs=3,
                        help='Verify local raw Ed25519 files before reading the target release')
        if action in ('pull','run'):s.add_argument('--budget',type=int)
        if action=='diff':s.add_argument('--old-pin',required=True)
        if action=='plan':
            s.add_argument('--profiles',type=Path,required=True)
            for name in ['ram','disk','download','prompt','tokens']:
                s.add_argument('--'+name,type=int,required=True)
        if action=='run':
            s.add_argument('prompt')
            s.add_argument('--tokens',type=int,default=24)
    a=p.parse_args()
    if getattr(a,'signed',None):
        from .authenticity import verify_release
        release,key,sig=a.signed
        with Path(key).open('rb') as public,Path(sig).open('rb') as signature:
            verify_release(release,a.pin,public.read(33),signature.read(65))
    if a.action=='estimate-source':
        from .progressive import _config
        from .streaming import source_geometry
        source=a.source.expanduser()
        if not source.is_dir():
            p.error('estimate-source requires a local model directory')
        print(json.dumps(source_geometry(source,_config(source)),indent=2))
        return
    if a.action=='profile':
        from .profiler import profile
        print(json.dumps([profile(a.pin,a.cache,a.bits,a.prompt,a.tokens,a.repeats)],indent=2))
        return
    if a.action=='convert':
        if a.calibration is not None:
            from .calibrate import convert_priority
            print(json.dumps(convert_priority(a.source,a.registry,a.name,a.calibration,
                              fraction=.25 if a.fraction is None else a.fraction,refit_scales=a.refit_scales),indent=2))
            return
        if a.fraction is not None or a.refit_scales:p.error('Mixed options require --calibration')
        src=Path(a.source)
        if not (src/'manifest.json').is_file():src=Bitloom.prepare(a.source)
        print(publish(src,a.registry,a.name))
    elif a.action=='run':
        m=PackedSession(a.registry,a.pin,a.bits,cache_dir=a.cache,offline=a.offline,budget=a.budget)
        print(m.generate(a.prompt,max_new_tokens=a.tokens))
    else:
        budget=a.download if a.action=='plan' else getattr(a,'budget',None)
        s=Store(a.registry,a.pin,a.cache,a.offline,budget=budget)
        if a.action=='plan':
            from .planning import plan
            result=plan(s,json.loads(a.profiles.read_bytes()),minimum=a.bits,
                        ram=a.ram,disk=a.disk,download=a.download,prompt=a.prompt,tokens=a.tokens)
            print(json.dumps(result,indent=2))
            if result['selected'] is None:raise SystemExit(2)
            return
        if a.action=='diff':
            from .planning import compare_versions
            old=Store(a.registry,a.old_pin,a.cache,offline=True)
            print(json.dumps(compare_versions(old,s,a.bits),indent=2))
            return
        print(json.dumps(s.pull(a.bits,budget) if a.action=='pull' else {b:s.estimate(b) for b in TIERS}))
if __name__=='__main__':main()
