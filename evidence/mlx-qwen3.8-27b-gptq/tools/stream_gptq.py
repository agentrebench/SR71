"""Layer-streaming GPTQ quantizer for Qwen3.5-family (Qwen3.8-27B) into MLX format.

Design (port of SR71's streaming-teacher discipline):
  * one decoder layer resident in bf16 at a time,
  * calibration hidden states carried layer-to-layer (quantized outputs propagate,
    standard GPTQ sequential practice),
  * per-role bit widths, GPTQ error compensation, optional MSE (clip-search) scales,
  * exact MLX affine packing with GPTQ's own scales/biases,
  * incremental on-disk checkpoints so a crash resumes at layer k.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.quant.utils import load_data
from mlx_lm.utils import load_model, load_tokenizer, load_config, make_shards


# ----------------------------------------------------------------------------- policy


def bit_policy(path: str, recipe: str) -> dict | None:
    """Return {'bits', 'group_size'} for a quantizable module path, or None to keep bf16."""
    g = 64
    if recipe == "r12":  # ~12 GB
        if path.endswith("embed_tokens"):
            return {"bits": 4, "group_size": g}
        if path.endswith("lm_head"):
            return {"bits": 4, "group_size": g}
        if ".self_attn." in path:
            return {"bits": 4, "group_size": g}
        if path.endswith("in_proj_b") or path.endswith("in_proj_a"):
            return {"bits": 8, "group_size": g}
        return {"bits": 3, "group_size": g}
    if recipe == "r10":  # ~10.5 GB: gate/up at 2-bit
        if path.endswith("embed_tokens") or path.endswith("lm_head"):
            return {"bits": 4, "group_size": g}
        if ".self_attn." in path:
            return {"bits": 4, "group_size": g}
        if path.endswith("in_proj_b") or path.endswith("in_proj_a"):
            return {"bits": 8, "group_size": g}
        if path.endswith("gate_proj") or path.endswith("up_proj"):
            return {"bits": 2, "group_size": g}
        return {"bits": 3, "group_size": g}
    raise ValueError(recipe)


# ----------------------------------------------------------------------------- packing


def pack_affine(q: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes (rows, cols) into MLX's little-endian uint32 bitstream."""
    rows, cols = q.shape
    assert (cols * bits) % 32 == 0
    q = q.astype(np.uint64)
    if 32 % bits == 0:
        per = 32 // bits
        q = q.reshape(rows, cols // per, per)
        shifts = (np.arange(per, dtype=np.uint64) * bits).astype(np.uint64)
        return (q << shifts).sum(axis=-1).astype(np.uint32)
    # general bitstream (3, 5, 6 bits): expand to bits and repack in 32s
    bitmat = ((q[..., None] >> np.arange(bits, dtype=np.uint64)) & 1).astype(np.uint8)
    bitmat = bitmat.reshape(rows, cols * bits // 32, 32)
    shifts = np.arange(32, dtype=np.uint64)
    return (bitmat.astype(np.uint64) << shifts).sum(axis=-1).astype(np.uint32)


def check_packing():
    mx.random.seed(1)
    for bits in (2, 3, 4, 8):
        W = mx.random.normal((4, 128))
        wq, s, b = mx.quantize(W, group_size=64, bits=bits)
        q = mx.clip(mx.round((W.reshape(4, -1, 64) - b[..., None]) / s[..., None]), 0, 2**bits - 1)
        mine = pack_affine(np.array(q).reshape(4, -1).astype(np.int64), bits)
        assert np.array_equal(mine, np.array(wq)), bits


# ----------------------------------------------------------------------------- GPTQ core


def to_bf16_np(x: np.ndarray) -> np.ndarray:
    """Round fp32 numpy to bf16 precision (returned as fp32)."""
    u = x.astype(np.float32).view(np.uint32)
    # round-to-nearest-even on the low 16 bits
    lsb = (u >> 16) & 1
    u = (u + 0x7FFF + lsb) & 0xFFFF0000
    return u.view(np.float32)


def find_params(Wg: np.ndarray, bits: int, mse: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per-row affine scale/bias for a (rows, gs) group; values rounded to bf16.

    With mse=True, performs the GPTQ-style clip search (shrink range, pick the
    shrink minimising the p=2.4 error) -- the port of SR71's MSE weight-scale control.
    """
    maxq = 2**bits - 1
    wmin = Wg.min(axis=1)
    wmax = Wg.max(axis=1)
    # guarantee non-degenerate range
    same = wmax == wmin
    wmax = np.where(same, wmin + 1e-6, wmax)

    def sb(lo, hi):
        s = (hi - lo) / maxq
        b = lo
        s = to_bf16_np(s)
        b = to_bf16_np(b)
        s = np.where(s == 0, 1e-8, s)
        return s, b

    s, b = sb(wmin, wmax)
    if not mse:
        return s, b
    best_err = np.full(Wg.shape[0], np.inf, dtype=np.float32)
    best_s, best_b = s.copy(), b.copy()
    for p in np.linspace(1.0, 0.75, 11):
        lo = wmin * p
        hi = wmax * p
        s1, b1 = sb(lo, hi)
        q = np.clip(np.round((Wg - b1[:, None]) / s1[:, None]), 0, maxq)
        deq = q * s1[:, None] + b1[:, None]
        err = (np.abs(deq - Wg) ** 2.4).sum(axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, s1, best_s)
        best_b = np.where(better, b1, best_b)
    return best_s, best_b


def gptq_quantize_weight(
    W: np.ndarray,
    H: np.ndarray,
    bits: int,
    group_size: int,
    blocksize: int = 128,
    percdamp: float = 0.01,
    mse: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """GPTQ on W (rows=out, cols=in) with Hessian H (in x in). Returns
    (packed_uint32, scales_bf16_as_f32, biases_bf16_as_f32, proxy_loss)."""
    rows, cols = W.shape
    W = W.astype(np.float32).copy()
    H = np.ascontiguousarray(H, dtype=np.float32)
    dead = np.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    damp = percdamp * np.mean(np.diag(H))
    H[np.diag_indices(cols)] += damp
    with mx.stream(mx.cpu):
        Hm = mx.array(H)
        Lm = mx.linalg.cholesky(Hm)
        Hinv_m = mx.linalg.cholesky_inv(Lm)
        Um = mx.linalg.cholesky(Hinv_m, upper=True)
        mx.eval(Um)
    Hinv = np.array(Um, dtype=np.float32)
    del Hm, Lm, Hinv_m, Um

    maxq = 2**bits - 1
    Q = np.zeros_like(W, dtype=np.uint8)
    n_groups = cols // group_size
    scales = np.zeros((rows, n_groups), dtype=np.float32)
    biases = np.zeros((rows, n_groups), dtype=np.float32)
    losses = np.zeros(rows, dtype=np.float32)

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].copy()
        Err1 = np.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(count):
            col = i1 + i
            if col % group_size == 0:
                gi = col // group_size
                s, b = find_params(W1[:, i : i + group_size], bits, mse)
                scales[:, gi] = s
                biases[:, gi] = b
            gi = col // group_size
            s = scales[:, gi]
            b = biases[:, gi]
            w = W1[:, i]
            d = Hinv1[i, i]
            q = np.clip(np.round((w - b) / s), 0, maxq)
            Q[:, col] = q.astype(np.uint8)
            deq = q * s + b
            losses += (w - deq) ** 2 / d**2
            err = (w - deq) / d
            W1[:, i:] -= np.outer(err, Hinv1[i, i:])
            Err1[:, i] = err
        W[:, i1:i2] = W1  # keep updated block for group param computation consistency
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    packed = pack_affine(Q, bits)
    return packed, scales, biases, float(losses.sum() / 2)


def rtn_quantize_weight(W: np.ndarray, bits: int, group_size: int, mse: bool):
    rows, cols = W.shape
    maxq = 2**bits - 1
    Q = np.zeros((rows, cols), dtype=np.uint8)
    n_groups = cols // group_size
    scales = np.zeros((rows, n_groups), dtype=np.float32)
    biases = np.zeros((rows, n_groups), dtype=np.float32)
    for gi in range(n_groups):
        Wg = W[:, gi * group_size : (gi + 1) * group_size].astype(np.float32)
        s, b = find_params(Wg, bits, mse)
        scales[:, gi] = s
        biases[:, gi] = b
        Q[:, gi * group_size : (gi + 1) * group_size] = np.clip(np.round((Wg - b[:, None]) / s[:, None]), 0, maxq)
    return pack_affine(Q, bits), scales, biases


# ----------------------------------------------------------------------------- catcher


class Catcher(nn.Module):
    def __init__(self, module: nn.Linear):
        super().__init__()
        self.module = module
        self.H = None
        self.n = 0

    def __call__(self, x, *args, **kwargs):
        xf = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        prod = xf.T @ xf
        self.H = prod if self.H is None else self.H + prod
        self.n += xf.shape[0]
        return self.module(x, *args, **kwargs)


def make_quantized_linear(linear: nn.Linear, packed, scales, biases, bits, group_size):
    ql = linear.to_quantized(bits=bits, group_size=group_size)
    ql.weight = mx.array(packed)
    ql.scales = mx.array(scales).astype(mx.bfloat16)
    ql.biases = mx.array(biases).astype(mx.bfloat16)
    if "bias" in linear:
        ql.bias = linear.bias
    mx.eval(ql.parameters())
    return ql


# ----------------------------------------------------------------------------- driver


def run_layer(layer, x, mask, bs, extra=None):
    outs = []
    for s in range(0, x.shape[0], bs):
        y = layer(x[s : s + bs], mask=mask, cache=None)
        if extra is not None:
            mx.eval(y, *[e.H for e in extra if e.H is not None])
        else:
            mx.eval(y)
        outs.append(y)
    return mx.concatenate(outs, axis=0)


def rel_err(a, b):
    num = mx.sum((a.astype(mx.float32) - b.astype(mx.float32)) ** 2)
    den = mx.sum(b.astype(mx.float32) ** 2)
    return float(mx.sqrt(num / den))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--recipe", default="r12")
    ap.add_argument("--num-samples", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--no-mse", action="store_true")
    ap.add_argument("--rtn", action="store_true", help="skip GPTQ (RTN with same policy)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    check_packing()
    mse = not args.no_mse
    src = Path(args.src)
    dst = Path(args.dst)
    work = dst / "_work"
    work.mkdir(parents=True, exist_ok=True)

    config = load_config(src)
    tokenizer = load_tokenizer(src)
    model, config = load_model(src, lazy=True)
    text = model.language_model
    inner = text.model
    layers = inner.layers
    print(f"layers={len(layers)}", flush=True)

    quant_cfg = {"group_size": 64, "bits": 3, "mode": "affine"}
    report_path = work / "report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {"layers": {}, "quant": {}}

    def save_layer_weights(prefix_path: str, module: nn.Module, tag: str):
        params = dict(tree_flatten(module.parameters(), prefix="." + prefix_path))
        mx.eval(params)
        mx.save_safetensors(str(work / f"{tag}.safetensors"), params, metadata={"format": "mlx"})
        return params

    # ---- calibration data & embeddings
    mx.random.seed(args.seed)
    state_path = work / "state.safetensors"
    meta_path = work / "state.json"
    if state_path.exists() and meta_path.exists():
        st = json.loads(meta_path.read_text())
        start = st["next_layer"]
        x = mx.load(str(state_path))["x"]
        mx.eval(x)
        print(f"resuming at layer {start}", flush=True)
    else:
        data = load_data(tokenizer, num_samples=args.num_samples, sequence_length=args.seq_len)
        mx.eval(data)
        print(f"calibration tokens: {data.shape}", flush=True)
        emb = inner.embed_tokens
        pol = bit_policy("language_model.model.embed_tokens", args.recipe)
        W = np.array(emb.weight.astype(mx.float32))
        packed, s, b = rtn_quantize_weight(W, pol["bits"], pol["group_size"], mse)
        qemb = emb.to_quantized(bits=pol["bits"], group_size=pol["group_size"])
        qemb.weight = mx.array(packed)
        qemb.scales = mx.array(s).astype(mx.bfloat16)
        qemb.biases = mx.array(b).astype(mx.bfloat16)
        mx.eval(qemb.parameters())
        report["quant"]["language_model.model.embed_tokens"] = pol
        # embed the tokens with the *quantized* embedding so downstream sees real inputs
        x = qemb(data)
        mx.eval(x)
        save_layer_weights("language_model.model.embed_tokens", qemb, "embed")
        del W, emb, qemb
        inner.embed_tokens = nn.Identity()  # drop bf16 reference
        gc.collect()
        mx.clear_cache()
        start = 0
        mx.save_safetensors(str(state_path), {"x": x})
        meta_path.write_text(json.dumps({"next_layer": 0}))

    fa_mask = create_attention_mask(x, None)
    ssm_mask = create_ssm_mask(x, None)

    for li in range(start, len(layers)):
        t0 = time.time()
        layer = layers[li]
        is_lin = getattr(layer, 'is_linear', False)
        mask = ssm_mask if is_lin else fa_mask
        prefix = f"language_model.model.layers.{li}"
        # materialize this layer's weights
        mx.eval(layer.parameters())
        # wrap linears with catchers
        lin_paths = [(k, m) for k, m in tree_flatten(layer.leaf_modules(), is_leaf=nn.Module.is_module) if isinstance(m, nn.Linear)]
        catchers = {k: Catcher(m) for k, m in lin_paths}
        layer.update_modules(tree_unflatten(list(catchers.items())))
        x_ref = run_layer(layer, x, mask, args.batch, extra=list(catchers.values()))
        # restore plain linears
        layer.update_modules(tree_unflatten([(k, c.module) for k, c in catchers.items()]))

        # GPTQ each linear
        new_mods = []
        stats = {}
        for k, c in catchers.items():
            full = f"{prefix}.{k}"
            pol = bit_policy(full, args.recipe)
            lin = c.module
            H = np.array(c.H)
            c.H = None
            W = np.array(lin.weight.astype(mx.float32))
            tq = time.time()
            if args.rtn:
                packed, s, b = rtn_quantize_weight(W, pol["bits"], pol["group_size"], mse)
                loss = -1.0
            else:
                packed, s, b, loss = gptq_quantize_weight(W, H, pol["bits"], pol["group_size"], mse=mse)
            ql = make_quantized_linear(lin, packed, s, b, pol["bits"], pol["group_size"])
            new_mods.append((k, ql))
            report["quant"][full] = pol
            stats[k] = {"bits": pol["bits"], "shape": list(W.shape), "gptq_loss": loss, "sec": round(time.time() - tq, 1)}
            del W, H, lin
        layer.update_modules(tree_unflatten(new_mods))
        del catchers
        gc.collect()
        mx.clear_cache()

        x_q = run_layer(layer, x, mask, args.batch)
        e_out = rel_err(x_q, x_ref)
        # save quantized layer params (all params incl. norms/conv/A_log)
        save_layer_weights(prefix, layer, f"layer{li:03d}")
        # propagate quantized activations
        x = x_q
        del x_ref, x_q
        mx.eval(x)
        # replace layer with a lightweight placeholder to release memory
        layers[li] = nn.Identity()
        del layer
        gc.collect()
        mx.clear_cache()
        mx.save_safetensors(str(state_path), {"x": x})
        meta_path.write_text(json.dumps({"next_layer": li + 1}))
        report["layers"][str(li)] = {"rel_out_err": e_out, "sec": round(time.time() - t0, 1), "linears": stats}
        report_path.write_text(json.dumps(report, indent=1))
        peak = mx.get_peak_memory() / 1e9
        print(f"layer {li:2d} {'lin ' if is_lin else 'attn'} rel_err={e_out:.4f}  {time.time()-t0:6.1f}s  peak={peak:.1f}GB", flush=True)

    # ---- final norm + lm_head
    tied = bool(getattr(text.args, "tie_word_embeddings", False))
    if tied and not (work / "head.safetensors").exists():
        params = dict(tree_flatten(inner.norm.parameters(), prefix=".language_model.model.norm"))
        mx.eval(params)
        mx.save_safetensors(str(work / "head.safetensors"), params, metadata={"format": "mlx"})
    if not (work / "head.safetensors").exists():
        h = inner.norm(x)
        mx.eval(h)
        head = text.lm_head
        mx.eval(head.parameters())
        pol = bit_policy("language_model.lm_head", args.recipe)
        hf = h.reshape(-1, h.shape[-1]).astype(mx.float32)
        H = np.array(hf.T @ hf)
        W = np.array(head.weight.astype(mx.float32))
        t0 = time.time()
        if args.rtn:
            packed, s, b = rtn_quantize_weight(W, pol["bits"], pol["group_size"], mse)
        else:
            # row-chunk to bound memory
            chunks = [gptq_quantize_weight(W[r : r + 31040], H, pol["bits"], pol["group_size"], mse=mse) for r in range(0, W.shape[0], 31040)]
            packed = np.concatenate([c[0] for c in chunks])
            s = np.concatenate([c[1] for c in chunks])
            b = np.concatenate([c[2] for c in chunks])
        qh = make_quantized_linear(head, packed, s, b, pol["bits"], pol["group_size"])
        report["quant"]["language_model.lm_head"] = pol
        params = dict(tree_flatten(qh.parameters(), prefix=".language_model.lm_head"))
        params.update(dict(tree_flatten(inner.norm.parameters(), prefix=".language_model.model.norm")))
        mx.eval(params)
        mx.save_safetensors(str(work / "head.safetensors"), params, metadata={"format": "mlx"})
        report["head_sec"] = round(time.time() - t0, 1)
        report_path.write_text(json.dumps(report, indent=1))
        print(f"lm_head done {time.time()-t0:.1f}s", flush=True)
        del W, H, head, qh, params

    # ---- assemble final model directory
    weights = {}
    for f in sorted(work.glob("*.safetensors")):
        if f.name == "state.safetensors":
            continue
        weights.update(mx.load(str(f)))
    total = sum(v.nbytes for v in weights.values())
    print(f"total quantized bytes: {total/1e9:.3f} GB over {len(weights)} tensors", flush=True)
    shards = make_shards(weights)
    fmt = "model-{:05d}-of-{:05d}.safetensors" if len(shards) > 1 else "model.safetensors"
    index = {"metadata": {"total_size": total}, "weight_map": {}}
    for i, shard in enumerate(shards):
        name = fmt.format(i + 1, len(shards))
        mx.save_safetensors(str(dst / name), shard, metadata={"format": "mlx"})
        for k in shard:
            index["weight_map"][k] = name
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    # config
    q = dict(quant_cfg)
    q.update(report["quant"])
    config = load_config(src)
    config.pop("vision_config", None)
    config["quantization"] = q
    config["quantization_config"] = q
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    tokenizer.save_pretrained(dst)
    for p in ["generation_config.json"]:
        if (src / p).exists():
            shutil.copy(src / p, dst)
    print("saved", dst, flush=True)


if __name__ == "__main__":
    main()
