"""Memory-capped wrapper around `python -m mlx_lm evaluate` for a 24 GB Mac.
- caps MLX allocations (mx.set_memory_limit) so a spike fails fast instead of swapping
- forces BatchGenerator to decode few sequences at once (default 32 -> COMPLETION_BS)
Usage: python eval_lowmem.py [--mem-gb 15] [--completion-bs 4] <mlx_lm evaluate args...>
"""
import sys, os
import mlx.core as mx
mem_gb = 15.0; cbs = 4; argv = sys.argv[1:]
if "--mem-gb" in argv:
    i = argv.index("--mem-gb"); mem_gb = float(argv[i+1]); del argv[i:i+2]
if "--completion-bs" in argv:
    i = argv.index("--completion-bs"); cbs = int(argv[i+1]); del argv[i:i+2]
mx.set_memory_limit(int(mem_gb * 2**30))
mx.set_cache_limit(512 * 2**20)
import importlib; g = importlib.import_module("mlx_lm.generate")
_orig = g.BatchGenerator.__init__
def _init(self, *a, **kw):
    kw.setdefault("completion_batch_size", cbs)
    kw.setdefault("prefill_batch_size", 1)
    kw.setdefault("prefill_step_size", 1024)
    return _orig(self, *a, **kw)
g.BatchGenerator.__init__ = _init
import mlx_lm.evaluate as ev
sys.argv = ["mlx_lm.evaluate"] + argv
ev.main()
