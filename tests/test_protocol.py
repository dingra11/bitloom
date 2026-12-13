"""Exercise rotation scoring, model selection, and the independent auditor on invented data."""
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

from bitloom_cli import rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'validation'))
import audit_final
import freeze


class Protocol(unittest.TestCase):
    def test_permutation_vs_letter(self):
        orders=rotation.orders('example')
        same=[p.index(2) for p in orders]
        a=rotation.metrics([('example',2,same)])
        self.assertEqual((a['balanced_pct'],a['consistent_pct']),(100,100))
        b=rotation.metrics([('example',2,[2]*5)])
        self.assertEqual((b['balanced_pct'],b['consistent_pct'],b['original_pct']),(25,0,100))

    def test_selection(self):
        def item(n,accuracy=83,ppl=24,size=400,ok=True):
            return dict(condition='rank'+str(n),balanced_pct=accuracy,wiki_ppl=ppl,
                        bytes=size,within_budget=ok)
        rows=[item(0,98,25.01),item(1,95,ok=False),item(2,83,25),item(3),item(4,size=390)]
        self.assertEqual(freeze.choose(rows),rows[4])

    def test_audit_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            path=p/'mock.zip'
            def data(x):
                return json.dumps(x).encode()
            def sha(b):
                return hashlib.sha256(b).hexdigest()
            files={'base.sf3':dict(bytes=100,sha256='synthetic'),
                   'plus1.sf4':dict(bytes=100),'plus4.sf8':dict(bytes=900)}
            manifest=data(dict(files=files))
            total=100+len(manifest)
            (p/'adapter.npz').write_bytes(b'abc')
            profile=dict(validation_sha256={},base_sha256='synthetic',expected_bytes=total+3,
                         full_bytes=total+1000,corrections={'adapter.npz':dict(bytes=3,sha256=sha(b'abc'))})
            (p/'profile.json').write_bytes(data(profile))
            ids=[str(i) for i in range(400)]
            sample=dict(wiki=ids[:64],arc=[[k,k,'B'] for k in ids])
            rows=[[k,1,[order.index(1) for order in rotation.orders(k)]] for k in ids]
            raw=[[[int(x==a) for x in range(4)] for a in pred] for _,_,pred in rows]
            for corrupt in [False,True]:
                summaries=[]
                with zipfile.ZipFile(path,'w') as z:
                    z.writestr('manifest.json',manifest)
                    z.writestr('protocol/profile.json',data(profile))
                    z.writestr('run.json',data(dict(profile_sha256=sha(data(profile)))))
                    z.writestr('build.json',data(dict(manifest_sha256=sha(manifest))))
                    z.writestr('transfer.json',data([dict(delta_bytes=n,repeat_bytes=0) for n in [total+3,100,900]]))
                    z.writestr('sample.json',data(sample))
                    z.writestr('cli.json',data(dict(exit_code=0,stdout=json.dumps(dict(answer='B',logits=[1,2,0,0])))))
                    z.writestr('generate.json',data(dict(exit_code=0,stdout=json.dumps(dict(response='test')))))
                    for k in ['protocol/used_ids','dataset_hashes','protocol/hashes']:
                        z.writestr(k+'.json',b'[]')
                    for name,amount in [('reference',None),('base',total),('frozen',total+3)]:
                        s=dict(condition=name,bytes=amount,within_budget=bool(amount),**rotation.metrics(rows),
                               wiki_tokens=64,wiki_nll=1.,wiki_ppl=math.e,target_met=bool(amount))
                        summaries.append(s)
                        if corrupt and name=='frozen':
                            raw[7][1]=[0]*4
                            raw[7][1][(rows[7][2][1]+1)%4]=1
                        z.writestr('result_'+name+'.json',data(dict(summary=s,rows=rows,raw=raw,offset=None,token_nll=[[1]]*64)))
                    f=io.StringIO()
                    w=csv.DictWriter(f,fieldnames=list(s))
                    w.writeheader()
                    w.writerows(summaries)
                    z.writestr('summary.csv',f.getvalue())
                with redirect_stdout(io.StringIO()):
                    if corrupt:
                        with self.assertRaises(AssertionError):
                            audit_final.audit(path,p)
                    else:
                        audit_final.audit(path,p)
