"""Paired loop-vs-control table over eval_budget/ results (thinking budget on both arms)."""
import json,os,sys,glob
from math import comb
def load(p):
    return {json.loads(l)['id']:json.loads(l) for l in open(p)} if os.path.exists(p) else None
def sign(w,l):
    n=w+l
    return 1.0 if n==0 else min(1,2*sum(comb(n,k) for k in range(0,min(w,l)+1))/2**n)
models=sys.argv[1:] or ['a3b','30b','gptoss','a35']
for m in models:
  for b in ('gsm8k_test','math500','mmlupro'):
    W=Lo=0; rows=[]
    for s in ('','_s1','_s2','_s3','_s4'):
      L=load(f'runs/v3_{m}_loop{s}/eval_budget/{b}_think_T2.jsonl');C=load(f'runs/v3_{m}_ctrl{s}/eval_budget/{b}_think_T2.jsonl')
      if not L and not C: continue
      if not L or not C or len(L)<150 or len(C)<150:
        print(f"{m}{s or '_s0'} {b} partial {len(L or [])}/{len(C or [])}"); continue
      ids=[i for i in L if i in C]
      w=sum(L[i]['ok'] and not C[i]['ok'] for i in ids); l=sum(C[i]['ok'] and not L[i]['ok'] for i in ids)
      a=100*sum(L[i]['ok'] for i in ids)/len(ids);a2=100*sum(C[i]['ok'] for i in ids)/len(ids)
      t=sum(L[i]['think_tokens'] for i in ids)/len(ids);t2=sum(C[i]['think_tokens'] for i in ids)/len(ids)
      na=lambda D:sum(1 for i in ids if D[i]['finish']=='stop' and '</think>' not in D[i]['text'])
      W+=w;Lo+=l; rows.append((t,t2))
      print(f"{m}{s or '_s0'} {b} acc {a:.1f}/{a2:.1f} W/L {w}/{l} p={sign(w,l):.2f} think {t:.0f}/{t2:.0f} ({100*(t/t2-1):+.0f}%) noans {na(L)}/{na(C)}")
    if len(rows)>1:
      print(f"  POOLED {m} {b}: W/L {W}/{Lo} p={sign(W,Lo):.3f} think {sum(r[0] for r in rows)/len(rows):.0f}/{sum(r[1] for r in rows)/len(rows):.0f}")
for p in sorted(glob.glob('runs/*stock/eval_budget/*.summary.json')):
    d=json.load(open(p)); print(p.split('/')[1],d['bench'],round(100*d['acc'],1),d['mean_tokens'])
