import argparse, time, json
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
ap=argparse.ArgumentParser(); ap.add_argument("--model"); ap.add_argument("--out"); a=ap.parse_args()
model,tok=load(a.model)
text=open("/Users/marq/mlxwork/wikitext2_test.txt").read()
ids=tok.encode(text)
res=[]
for plen in (128,1024,4096):
    prompt=tok.decode(ids[:plen])
    mx.reset_peak_memory()
    # warm
    generate(model,tok,prompt=prompt[:200],max_tokens=8,verbose=False)
    t0=time.time()
    from mlx_lm.generate import stream_generate
    n=0; ttft=None
    for r in stream_generate(model,tok,prompt,max_tokens=128,sampler=make_sampler(0.0)):
        if ttft is None: ttft=time.time()-t0; pt=r.prompt_tokens; pps=r.prompt_tps
        n+=1; last=r
    res.append({"prompt_tokens":pt,"prompt_tps":pps,"ttft_s":ttft,"gen_tps":last.generation_tps,"peak_gb":last.peak_memory})
    print(res[-1],flush=True)
open(a.out,"w").write(json.dumps(res,indent=1))
