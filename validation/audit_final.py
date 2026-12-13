"""Recompute independent metrics and percentile CIs from saved outputs."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import sys
import zipfile
import numpy as np


def audit(archive, folder):
    if not __debug__:
        raise RuntimeError('Assertions required')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in z.namelist():
            if name.endswith('error.txt'):
                raise ValueError(z.read(name).decode(errors='replace'))
        def load(name):
            return json.loads(z.read(name+'.json'))
        profile=json.loads((folder/'profile.json').read_bytes())
        assert z.read('protocol/profile.json')==(folder/'profile.json').read_bytes()
        assert load('run')['profile_sha256']==hashlib.sha256((folder/'profile.json').read_bytes()).hexdigest()
        for name,digest in profile['validation_sha256'].items():
            assert hashlib.sha256(z.read('protocol/'+name)).hexdigest()==digest
        assert load('dataset_hashes')==load('protocol/hashes')
        manifest=load('manifest')
        assert hashlib.sha256(z.read('manifest.json')).hexdigest()==load('build')['manifest_sha256']
        files=manifest['files']
        base=len(z.read('manifest.json'))+sum(e['bytes'] for k,e in files.items() if k not in ('plus1.sf4','plus4.sf8'))
        full=base+files['plus1.sf4']['bytes']+files['plus4.sf8']['bytes']
        assert files['base.sf3']['sha256']==profile['base_sha256']
        assert full==profile['full_bytes']
        total=base
        for name,entry in profile['corrections'].items():
            data=(folder/name).read_bytes()
            assert hashlib.sha256(data).hexdigest()==entry['sha256'] and len(data)==entry['bytes']
            total+=len(data)
        assert total==profile['expected_bytes']
        moves=load('transfer')
        assert [m['delta_bytes'] for m in moves]==[total,files['plus1.sf4']['bytes'],files['plus4.sf8']['bytes']]
        assert all(m['repeat_bytes']==0 for m in moves)
        sample=load('sample')
        ids=[r[0] for r in sample['arc']]
        assert len(set(ids))==len(ids)==len({r[1] for r in sample['arc']})==400
        assert not set(ids)&set(load('protocol/used_ids'))
        assert len(set(sample['wiki']))==len(sample['wiki'])==64
        rows=list(csv.DictReader(io.StringIO(z.read('summary.csv').decode())))
        assert [s['condition'] for s in rows]==['reference','base','frozen']
        hit={}
        for row,size in zip(rows,[None,base,total]):
            k=row['condition']
            d=load('result_'+k)
            s=d['summary']
            assert row=={key:'' if value is None else str(value) for key,value in s.items()}
            raw=np.array(d['raw'],dtype='f4')
            assert raw.shape==(400,5,4) and np.isfinite(raw).all()
            if k=='frozen' and 'offset.bin' in profile['corrections']:
                off=np.frombuffer((folder/'offset.bin').read_bytes(),dtype='<f4')
                assert len(off)==4 and d['offset']==off.tolist()
                raw+=off
            else:
                assert d['offset'] is None
            p=raw.argmax(-1)
            assert len(d['rows'])==400 and p.tolist()==[r[2] for r in d['rows']]
            scores=[]
            orig=stable=0
            for (q,_,letter),(uid,g,pred) in zip(sample['arc'],d['rows']):
                assert q==uid and g=='ABCD'.index(letter)
                order=list(range(4))
                random.Random('sf-3:'+str(uid)).shuffle(order)
                mapped=[order[(j+a)%4] for j,a in enumerate(pred[1:])]
                scores.append(25*mapped.count(g))
                stable+=len(set(mapped))==1
                orig+=pred[0]==g
            hit[k]=np.array(scores)
            check=dict(n=400,original_correct=orig,original_A=int((p[:,0]==0).sum()),
                       original_pct=orig/4,balanced_pct=np.mean(scores),consistent_pct=stable/4,
                       **{'pick_'+letter+'_pct':float((p[:,1:]==j).sum())/16 for j,letter in enumerate('ABCD')})
            assert all(v==s[key] for key,v in check.items())
            assert len(d['token_nll'])==64 and all(0<len(r)<=127 for r in d['token_nll'])
            losses=[v for r in d['token_nll'] for v in r]
            assert len(losses)==s['wiki_tokens'] and np.isfinite(losses).all() and min(losses)>=0
            mean=math.fsum(losses)/len(losses)
            assert math.isclose(mean,s['wiki_nll'],rel_tol=1e-12)
            assert math.isclose(math.exp(mean),s['wiki_ppl'],rel_tol=1e-12)
            fits=size is not None and size<=640000000 and 5*size<=2*full
            assert s['bytes']==size and s['within_budget']==fits
            assert s['target_met']==bool(fits and np.mean(scores)>=85 and math.exp(mean)<=25)
            print(k,size,check,math.exp(mean),s['target_met'])
        idx=np.random.default_rng(10).integers(0,400,(10000,400))
        for k in ('base','reference','absolute'):
            diff=hit['frozen']-(hit[k] if k!='absolute' else 0)
            print(k,diff.mean(),np.percentile(diff[idx].mean(1),[2.5,97.5]))
        for name in ('cli','generate'):
            record=load(name)
            assert record['exit_code']==0, record['stderr']
            answer=json.loads(record['stdout'])
            if name=='cli':
                scores=np.asarray(answer['logits'],dtype=float)
                assert scores.shape==(4,) and np.isfinite(scores).all()
                assert answer['answer']=='ABCD'[scores.argmax()]
            else:
                assert isinstance(answer['response'],str) and answer['response'].strip()
            print(name,answer)


if __name__=='__main__':
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
