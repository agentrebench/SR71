"""SR71-style logit fidelity of candidate vs reference model on held-out text.
Reports KL(ref||cand), top-1/top-5 agreement, relative L2 of logits, per-token NLL of both."""
import argparse, json, math, sys
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx_lm import load
ap=argparse.ArgumentParser(); ap.add_argument("--ref"); ap.add_argument("--cand"); ap.add_argument("--seq-len",type=int,default=1024); ap.add_argument("--out")
a=ap.parse_args()
wt=open("/Users/marq/mlxwork/wikitext2_test.txt").read()
readme=open("/Users/marq/Documents/projects/SR71/README.md").read()
code=open("/Users/marq/mlxwork/stream_gptq.py").read()
def build(tok):
    ids=tok.encode(wt); L=a.seq_len
    segs=[ids[i*L:(i+1)*L] for i in range(24,27)]          # segments unused by the PPL eval
    segs.append(tok.encode(readme)[:L]); segs.append(tok.encode(code)[:L])
    return mx.array(segs)
def logprobs(model, batch):
    out=[]
    for i in range(batch.shape[0]):
        lg=model(batch[i:i+1,:-1]).astype(mx.float32)
        lp=(lg-mx.logsumexp(lg,axis=-1,keepdims=True)).astype(mx.float16); mx.eval(lp); out.append(lp[0])
    return out
ref,tok=load(a.ref); batch=build(tok); ref_lp=logprobs(ref,batch)
mx.eval(ref_lp)
del ref; import gc; gc.collect(); mx.clear_cache()
cand,tok2=load(a.cand); cand_lp=logprobs(cand,batch)
res={"n_tokens":0,"kl_sum":0.0,"top1":0,"top5":0,"l2num":0.0,"l2den":0.0,"nll_ref":0.0,"nll_cand":0.0,"per_seq":[]}
for i,(r,c) in enumerate(zip(ref_lp,cand_lp)):
    r=r.astype(mx.float32); c=c.astype(mx.float32)
    tgt=batch[i,1:]
    kl=mx.sum(mx.exp(r)*(r-c),axis=-1)                     # per token
    t1=(mx.argmax(r,-1)==mx.argmax(c,-1))
    top5=mx.argpartition(-c,5,axis=-1)[:,:5]
    t5=mx.any(top5==mx.argmax(r,-1)[:,None],axis=-1)
    l2n=mx.sum((r-c)**2); l2d=mx.sum(r**2)
    nr=-mx.take_along_axis(r,tgt[:,None],axis=-1).mean(); nc=-mx.take_along_axis(c,tgt[:,None],axis=-1).mean()
    mx.eval(kl,t1,t5,l2n,l2d,nr,nc)
    n=kl.shape[0]
    seq={"kl":kl.mean().item(),"top1":t1.mean().item(),"top5":t5.mean().item(),"rel_l2":math.sqrt(l2n.item()/l2d.item()),"ppl_ref":math.exp(nr.item()),"ppl_cand":math.exp(nc.item())}
    res["per_seq"].append(seq)
    res["n_tokens"]+=n; res["kl_sum"]+=kl.sum().item(); res["top1"]+=t1.sum().item(); res["top5"]+=t5.sum().item(); res["l2num"]+=l2n.item(); res["l2den"]+=l2d.item(); res["nll_ref"]+=nr.item()*n; res["nll_cand"]+=nc.item()*n
N=res["n_tokens"]
summary={"tokens":N,"mean_kl":res["kl_sum"]/N,"top1_agree":res["top1"]/N,"top5_agree":res["top5"]/N,"rel_l2":math.sqrt(res["l2num"]/res["l2den"]),"ppl_ref":math.exp(res["nll_ref"]/N),"ppl_cand":math.exp(res["nll_cand"]/N),"per_seq":res["per_seq"]}
print(json.dumps(summary,indent=1)); open(a.out,"w").write(json.dumps(summary,indent=1))
