import argparse, math, time, sys
import mlx.core as mx, mlx.nn as nn
from mlx_lm import load, generate
ap=argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--seq-len",type=int,default=2048); ap.add_argument("--max-seqs",type=int,default=40); ap.add_argument("--gen",action="store_true"); ap.add_argument("--batch",type=int,default=1)
a=ap.parse_args()
model,tok=load(a.model)
mx.reset_peak_memory()
text=open("/Users/marq/mlxwork/wikitext2_test.txt").read()
ids=tok.encode(text)
n=len(ids)//a.seq_len
n=min(n,a.max_seqs)
ids=mx.array(ids[:n*a.seq_len]).reshape(n,a.seq_len)
tot=0.0; cnt=0; t0=time.time()
for i in range(0,n,a.batch):
    b=ids[i:i+a.batch]
    logits=model(b[:,:-1]).astype(mx.float32)
    l=nn.losses.cross_entropy(logits,b[:,1:]); mx.eval(l)
    tot+=l.sum().item(); cnt+=l.size
print(f"PPL={math.exp(tot/cnt):.4f} tokens={cnt} seqs={n} peak={mx.get_peak_memory()/1e9:.2f}GB time={time.time()-t0:.0f}s")
if a.gen:
    prompt=tok.apply_chat_template([{"role":"user","content":"Explain in three sentences why the sky is blue, then write a Python function that returns the nth Fibonacci number."}],add_generation_prompt=True,tokenize=False)
    t0=time.time(); out=generate(model,tok,prompt=prompt,max_tokens=200,verbose=True)
