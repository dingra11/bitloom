"""Paired original-order + four balanced permutations per question."""
import random
from collections import Counter
import numpy as np


def orders(key):
    p=list(range(4))
    random.Random("sf-3:"+str(key)).shuffle(p)
    return [list(range(4))]+[p[i:]+p[:i] for i in range(4)]


def metrics(rows):
    tally=Counter()
    hits=stable=orig=0
    for key,gold,preds in rows:
        perms=orders(key)
        mapped=[p[a] for p,a in zip(perms,preds)]
        orig+=int(mapped[0]==gold)
        tally.update(preds[1:])
        hits+=sum(a==gold for a in mapped[1:])
        stable+=int(len(set(mapped[1:]))==1)
    n=len(rows)
    return dict(n=n,original_correct=orig,original_A=sum(r[2][0]==0 for r in rows),
                original_pct=100*orig/n,balanced_pct=100*hits/(4*n),
                consistent_pct=100*stable/n,**{f'pick_{k}_pct':100*tally[i]/(4*n) for i,k in enumerate('ABCD')})


def evaluate(net,tok,torch,device,arc,prompt):
    # Use only the last hidden vector to avoid full-sequence vocabulary logits.
    letters=[tok.encode(k,add_special_tokens=False).ids for k in 'ABCD']
    assert all(len(t)==1 for t in letters)
    positions=[t[0] for t in letters]
    rows=[]
    with torch.inference_mode():
        for key,q,opts,gold in arc:
            pred=[]
            for order in orders(key):
                s=q+'\n'+'\n'.join(k+'. '+opts[j] for k,j in zip('ABCD',order))
                ids=tok.encode(prompt(s+'\nReply with just one letter: A, B, C or D.'),add_special_tokens=False).ids
                x=torch.tensor([ids],device=device)
                h=net.model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False).last_hidden_state
                vals=net.get_output_embeddings()(h[:,-1,:])[0,positions].float()
                if not bool(torch.isfinite(vals).all()):raise FloatingPointError(key)
                pred.append(int(vals.argmax()))
            rows.append([key,'ABCD'.index(gold),pred])
            if len(rows)%50==0:print('Paired questions',len(rows),flush=True)
    return rows
