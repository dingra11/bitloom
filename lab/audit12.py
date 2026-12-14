"""Recompute new transport and Ollama smoke evidence without any network."""
from pathlib import Path
import json
from bitloom_cli import ggstage as g
from bitloom_cli.ggtransfer import parse
from multi12 import CASES,require,read,catalog
from probe12 import OPTIONS


def audit(out):
    key=out.name
    item=catalog(key)
    pack=read(out/'pack.json')
    require(pack['source']==item and g.digest(g.__file__)==pack['codec'],'pin or codec changed')
    require(g.digest(Path(__file__).with_name('multi12.py'))==pack['script'],'benchmark code changed')
    raw=(out/'manifest.json').read_bytes()
    m=parse(raw,pack['pin'])
    require(m['exact']==item['pin'] and sum(r[1] for r in m['chunks'])==item['size'],'wrong model')
    per_kind={}
    for k,n,*_ in m['chunks']:
        per_kind[k]=per_kind.get(k,0)+n
    require(per_kind==pack['layout']['layouts'],'tensor layout drift')
    report=dict(source_bytes=item['size'],manifest_bytes=len(raw),manifest_pin=pack['pin'],
                cases=len(CASES),matches={},standard_payload_estimate=pack['layout']['profiles']['standard']['base_bytes'])
    answers={}
    templates=set()
    for stage in ('preview','exact','standard'):
        received=read(out/(stage+'.json'))
        o=read(out/(stage+'-ollama.json'))
        require(o['sha256']==received['sha256'] and o['model']=='bitloom-'+o['sha256'][:20],'import')
        require(OPTIONS==o['options'],'options')
        templates.add(o['template'])
        if stage!='standard':
            j=int(stage=='exact')
            expected={} if j else {pack['pin']:len(raw)}
            for c in m['chunks']:
                if c[2+j]:
                    expected[c[2+j]]=g.sizes(c[0],c[1])[j]
            prefix=received.get('verified_prefix',[])
            require(prefix+received['requests']==[list(pair) for pair in expected.items()],'blob list')
            if prefix:
                require(stage=='exact' and g.digest(Path(__file__).with_name('resume12.py'))==received['recovery_script'],'resume script')
                report['verified_prefix_bytes']=sum(size for _,size in prefix)
                report['measured_resume_bytes']=received['body_bytes']
            else:
                require(not received['plan']['resumed_bytes'],'unexpected partial')
            require(m[stage]==o['sha256'] and sum(size for _,size in received['requests'])==received['body_bytes']
                    and received['repeat']==0,'model digest or size mismatch')
            plan=received['plan']
            require(plan['profile']=='compact' and plan['remaining_payload_bytes']+plan['manifest_fetched']==received['body_bytes'],'plan')
            report[stage+'_bytes']=sum(expected.values())
        answers[stage]=[]
        for i,(question,want) in enumerate(CASES):
            row=read(out/f'{stage}-{i:02}.json')
            answer=row['raw']['message']['content'].strip()
            require(row['raw']['done'] and row['raw']['model'].split(':')[0]==o['model'],'generation failed')
            require(row['question']==question and row['expected']==want and row['match']==(answer==want),'score mismatch')
            answers[stage].append(answer)
        report['matches'][stage]=sum(a==w for a,(_,w) in zip(answers[stage],CASES))
    require(len(templates)==1,'templates differ')
    report['changed_vs_exact']={k:[i for i,(a,b) in enumerate(zip(answers[k],answers['exact'])) if a!=b]
                                for k in ('preview','standard')}
    report['first_transfer_saving_pct']=round(100*(1-report['preview_bytes']/item['size']),4)
    report['cumulative_overhead_bytes']=report['preview_bytes']+report['exact_bytes']-item['size']
    return report

if __name__=='__main__':
    import sys
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
