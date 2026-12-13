"""Run only on verified archives. Refuse to replace an existing freeze."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from bitloom_cli import cli, correction, sfcodec
from holdout import N_ARC, N_WIKI, PRIOR_HASH, ROOT


def sha(data):
    return hashlib.sha256(data).hexdigest()


def choose(records):
    acceptable = [r for r in records if r['condition'].startswith('rank')
                  and r['within_budget'] and r['wiki_ppl'] <= 25]
    return max(acceptable, key=lambda x:(x['balanced_pct'],-x['wiki_ppl'],-x['bytes']))


def freeze(archives, output, wheel):
    records, hashes, sources = [], {}, {}
    for path in archives:
        with zipfile.ZipFile(path) as z:
            if z.testzip() or any(n.endswith('error.txt') for n in z.namelist()):
                raise ValueError('Use successful, audited experiments only')
            if json.loads(z.read('sizes.json'))['sha'] != cli.BASE_HASH:
                raise ValueError('Mismatched base')
            if json.loads(z.read('run.json'))['test_hash'] != 'a92981fcb83a60a34124dbb5aff69edd1a5576b6b34f21e31dc58018197d3e66':
                raise ValueError('Mismatched development set')
            hashes[path.name] = sfcodec.digest(path)
            for n in z.namelist():
                if n.startswith('result_rank'):
                    row = json.loads(z.read(n))['summary']
                    key = row['condition']
                    if key in sources:
                        raise ValueError('Duplicate candidate')
                    records.append(row)
                    sources[key] = path
    best = choose(records)
    key = best['condition']
    name = key.removesuffix('_cal')
    source = sources[key]
    files = {'adapter.npz':name+'.npz'}
    if key.endswith('_cal'):
        files['offset.bin'] = name+'.bin'
    output.mkdir(exist_ok=False)
    entries = {}
    with zipfile.ZipFile(source) as z:
        for fname, original in files.items():
            data = z.read(original)
            entries[fname] = dict(member=original,sha256=sha(data),bytes=len(data))
            (output/fname).write_bytes(data)
    correction.factors(output/'adapter.npz')
    if 'offset.bin' in files:
        correction.offset(output/'offset.bin')
    total=628914041+sum(v['bytes'] for v in entries.values())
    if total!=best['bytes'] or total>630653744:
        raise ValueError('Invalid byte count')
    profile = dict(condition=key,base_sha256=cli.BASE_HASH,corrections=entries,
                   development_archives=hashes,source=source.name,
                   expected_bytes=total,full_bytes=1576634361,
                   evaluation=dict(n_arc=N_ARC,n_wiki=N_WIKI,order='sf-3:',sample='sf-final-v1/',
                                   prior_ids_sha256=PRIOR_HASH,precision='fp32',temperature=None,
                                   wiki_limit=128,accuracy_min=85,ppl_max=25,max_bytes=640000000,
                                   max_fraction=0.4),wheel=wheel.name,wheel_sha256=sfcodec.digest(wheel),
                   validation_sha256={n:sfcodec.digest(ROOT/n) for n in
                                      ['holdout.py','evaluate.py','hashes.json','used_ids.json']})
    (output/'profile.json').write_text(json.dumps(profile,indent=2,sort_keys=True)+'\n')
    return profile


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('wheel',type=Path)
    p.add_argument('archives',nargs='+',type=Path)
    args = p.parse_args()
    print(json.dumps(freeze(args.archives,args.output,args.wheel),indent=2))
