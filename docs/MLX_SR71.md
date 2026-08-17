# MLX-SR71: porting SR71's compression discipline to Apple Silicon

Status: measured, 2026-08-15/16. Workdir `~/mlxwork` (not in this repo); this document
is the record of everything done, what was found, and the numbers.

## 1. Why

SR71's deliverables — CUDA leaf kernels, NVFP4 weight/KV formats, GB10-specific
baselines — do not port to Apple Silicon. What does port is the **methodology**:

- streaming-teacher quantization (one layer resident, teacher activations carried
  layer to layer, no full-model residency),
- per-role precision selection (different bit widths per projection role, not one
  global bit width),
- fidelity gates measured on the same harness before any claim.

Target machine: 24 GB M5 MacBook. Target model: Qwen3.8-27B (55.6 GB bf16; 64 layers,
hybrid 48 Gated-DeltaNet + 16 attention, hidden 5120, vocab 248,320). The stock
mlx-community 4-bit build is 16.05 GB and peaks at 18.75 GB during a 2048-token
forward — it runs on 24 GB only with nothing else open. Goal: a model that fits with
headroom, at a measurable and small quality cost.

## 2. What was built

`~/mlxwork/stream_gptq.py` (mlx 0.32, mlx-lm 0.31.3, venv `~/mlxwork/.venv`):

- **Layer-streaming GPTQ.** One decoder layer loaded in bf16 at a time; 55 × 2048
  calibration tokens (mlx-lm `calibration_v5`) forwarded through the already-quantized
  prefix so calibration reflects propagated error (standard sequential GPTQ).
  Peak 13.6 GB MLX memory for the whole 27B run.
- **Per-role bit policy** (`bit_policy`, recipe `r12`, group size 64):
  | role | bits | count |
  |---|---|---|
  | MLP gate/up/down | 3 | 192 |
  | DeltaNet in_proj_qkv, in_proj_z, out_proj | 3 | 144 |
  | DeltaNet in_proj_a, in_proj_b (48×5120, tiny) | 8 | 96 |
  | attention q/k/v/o | 4 | 64 |
  | embed_tokens, lm_head | 4 | 2 |
  A second recipe `r10` (gate/up at 2-bit, ~10.5 GB) is defined but **not run**.
- GPTQ error compensation with fp32 Hessians (fp64 copy caused swap), optional MSE
  clip-search scales, exact MLX little-endian affine packing so the output loads
  with stock `mlx_lm.load` and `mlx_lm evaluate` — no custom runtime.
- Resumable `_work/` checkpoints per layer (the 27B run was interrupted once by lid-close
  sleep and resumed at layer 41).
- Harnesses: `eval_ppl.py` (wikitext-2 test, N×2048 tokens, fp32 cross-entropy),
  `bench/fidelity.py` (SR71-style KL / top-1 / rel-L2 vs a reference; written, not run —
  needs both models resident), `bench/speed.py`, `bench/eval_lowmem.py` +
  `bench/run_suite_lowmem.sh` (memory-capped lm-eval, see §6).

## 3. Smoke test — Qwen3.5-0.8B (isolates the method from the model)

wikitext-2 PPL, same harness, all four variants runnable on this machine:

| variant | PPL |
|---|---|
| bf16 reference | 17.06 |
| stock mlx 4-bit RTN | 20.64 |
| **ours: r12 policy, GPTQ + MSE scales** | **20.38** |
| r12 policy, RTN (same bits, no GPTQ) | 27.56 |

Findings: (a) at the *same* mixed 3/4/8-bit policy, GPTQ error compensation is worth
7.2 PPL points (27.56 → 20.38) — the streaming teacher is what makes 3-bit MLPs
viable; (b) the mostly-3-bit r12 model matches or slightly beats stock 4-bit RTN
while being smaller. (Small model, so absolute PPLs are high; the ordering is the
result.)

## 4. Primary run — Qwen3.8-27B → `Qwen3.8-27B-mlx-gptq-r12`

- Output: **12.31 GB** over 1,847 tensors (vs 16.05 GB stock 4-bit, vs 55.6 GB bf16).
- Runtime: ~10.4 h of layer compute (622 min) + 2.7 min lm_head; ~2 min/layer early,
  ~4–6 min/layer late; peak 13.6 GB.
- Per-layer relative output error (quantized layer vs bf16 teacher on calibration
  activations) grows with depth: layers 0–15 mean 0.021, 16–31 0.037, 32–47 0.046,
  48–63 0.055 (max 0.067). Attention layers (4-bit) average 0.037 vs 0.041 for the
  3-bit DeltaNet/MLP layers. This is the same "late layers carry more error" shape SR71
  saw on the KV side, and it says the next bits to spend (if any) go to layers 40+.
  Full per-tensor GPTQ losses: `Qwen3.8-27B-mlx-gptq-r12/quantization_report.json`.

## 5. Results

### 5.1 Head-to-head vs stock mlx-community 4-bit (both measured on this machine)

| | ours: gptq-r12 | mlx-community 4-bit | delta |
|---|---|---|---|
| Size on disk | **12.31 GB** | 16.05 GB | −23% |
| Effective bits/weight | ≈3.5 | 4 (RTN, g64) | |
| wikitext-2 PPL, 20×2048 tokens | 6.948 | 6.775 | +0.17 (+2.5%) |
| Peak memory, PPL eval (incl. ~2 GB fp32 logits) | 15.9 GB | 18.75 GB | −2.9 GB |
| Decode, batch 1 | 9.7 tok/s | 8.4 tok/s | +15% |
| bf16 reference | not runnable on 24 GB | | |

### 5.2 Downstream tasks — gptq-r12 (`mlx_lm evaluate`, 0-shot, seed 0, no chat template)

| Task | n | metric | score |
|---|---|---|---|
| ARC-Challenge | 1172 (full test) | acc / acc_norm | 0.561 ± 0.015 / **0.580 ± 0.014** |
| HellaSwag | 500 | acc / acc_norm | 0.582 ± 0.022 / **0.744 ± 0.020** |
| WinoGrande | 500 | acc | **0.776 ± 0.019** |
| MMLU | 570 (10 per subject × 57) | acc | **0.840 ± 0.015** — STEM 0.779, humanities 0.877, other 0.854 |
| GSM8K | 50 | exact_match strict / flexible | **0.82 ± 0.055** / 0.84 ± 0.052 |

Raw outputs: `~/mlxwork/bench/Qwen3.8-27B-mlx-gptq-r12/{arc,hs,wg,mmlu,gsm}/eval_*`.

The stock 4-bit model was **not** run on these tasks (16 GB weights; the generation
task OOM-rebooted the machine on the first attempt) and no published lm-eval numbers
exist for it or for the official Qwen3.8-27B card on these tasks (Qwen reports
GPQA-Diamond 89.2, LiveCodeBench v6 90.3, SWE-bench Pro 61.7 — reasoning-mode agentic
evals, not comparable). So 5.2 is r12's absolute quality; 5.1 is the only
quantization-vs-quantization comparison.

## 6. Assessment — are the numbers good?

**As a quantization result: yes.** A mostly-3-bit model at +2.5% PPL over 4-bit RTN
is a small tax (3-bit is typically quoted at +5–15% over 4-bit); the 0.8B ablation
shows why — GPTQ+MSE recovers most of the RTN loss (§3). The practical win is real:
3.7 GB less disk, ~3 GB less peak RAM, 15% faster decode, and the model fits on the
24 GB machine with a browser open, which the stock build does not.

**As absolute quality: strong where it matters, with two numbers to not over-read.**
MMLU 0.84 and GSM8K 0.82 strict at 0-shot with no chat template are high and rule
out any collapse from 3-bit MLP/DeltaNet projections. ARC-Challenge 0.58 and
HellaSwag 0.744 (acc_norm) are lower than one expects from a 27B-class model
(strong 27–32B models typically land ~0.65–0.70 / ~0.80–0.85 on these). Two
candidate causes, and we cannot separate them yet: (a) harness effect — these
loglikelihood tasks are known to underrate instruct/thinking-tuned models run without
a chat template, and Qwen3.8 is such a model; (b) quantization. The 2.5% PPL gap
makes (b) an unlikely explanation for a ~10-point task gap, but that is inference,
not measurement.

**Statistical honesty.** n=50 on GSM8K (±5.5 pts) and n=500 on HellaSwag/WinoGrande
(±2 pts) are adequate to say "no degradation cliff", not to rank models within
5 points. MMLU at 10/subject is a stratified sample, not the full 14k.

**What would close the gap** (all cheap on RAM, none run yet — waiting on user go-ahead):
1. The 0.8B ablation on the same five tasks (bf16 vs stock 4-bit vs r12; ~2 GB RAM)
   — gives the task-level quantization delta the 27B can't.
2. Stock 4-bit 27B on the four loglikelihood tasks only (no generation), machine
   otherwise empty (~17 GB peak).
3. `bench/fidelity.py` (KL / top-1 agreement vs the 4-bit model as reference) once
   both fit sequentially — the SR71 logit gates, on the Mac.

## 7. Ops findings (load-bearing for anyone repeating this)

- **`mlx_lm evaluate` ignores `--batch-size` for generation tasks.** `batch_generate`
  decodes 32 sequences concurrently (BatchGenerator default). On this hybrid model that
  is 32 × (75 MB DeltaNet state + attention KV for ~1300-token 5-shot prompts) on top
  of the weights → **OOM reboot** on 24 GB during gsm8k. Fix: `bench/eval_lowmem.py`
  wraps evaluate with `mx.set_memory_limit(15 GB)` and patches BatchGenerator to
  `completion_batch_size=4, prefill_batch_size=1`. The rerun took 10 min with <0.5 GB
  swap. (Ironically the per-session recurrent state — the subject of the SR71
  sequence-state campaign — is exactly what blew the budget.)
- Run long jobs under `caffeinate -i -s`; a closed lid on battery sleeps the Mac
  regardless and stalled the 27B run for hours.
- Keep GPTQ Hessians fp32; the fp64 copy caused swap.
- Do not run the 16 GB stock model with anything else open on 24 GB.

## 8. Files

Copies of the small artifacts (tools, results, logs, report) are in-repo at
`evidence/mlx-qwen3.8-27b-gptq/` (SHA256SUMS pinned); model weights stay in `~/mlxwork`.

| path | what |
|---|---|
| `~/mlxwork/stream_gptq.py` | quantizer (recipes r12, r10) |
| `~/mlxwork/Qwen3.8-27B-mlx-gptq-r12/` | the 12.31 GB model + `quantization_report.json` |
| `~/mlxwork/Qwen3.8-27B-bf16/` | 55.6 GB source (deletable) |
| `~/mlxwork/Qwen3.8-27B-mlx-4bit-community/` | stock 4-bit comparison |
| `~/mlxwork/q08b-{bf16,4bit,rtn,r12,r12b}/` | 0.8B ablation models |
| `~/mlxwork/eval_ppl.py`, `wikitext2_test.txt` | PPL harness |
| `~/mlxwork/bench/` | fidelity.py, speed.py, eval_lowmem.py, run_suite*.sh, RESULTS.md, raw eval outputs, suite.log |
| `~/mlxwork/run27b.log`, `run27b_resume.log` | per-layer quantization logs |

## 9. Does the method generalize? Which models

Generic (ports to anything mlx-lm loads): layer-streaming GPTQ over `nn.Linear`
projections, per-role bit policy + MSE clip-search, MLX affine packing (bits limited
to {2,3,4,5,6,8}, group 32/64/128 — no NVFP4), and the fidelity gates.
Qwen3.5-family-specific today (~50 lines): `bit_policy` path names
(`linear_attn.in_proj_*`, `self_attn`, `mlp.*`), the `run_layer` adapter (attention +
SSM masks, Qwen layer signature), and the `language_model.model.*` shard naming.

| Model class | Applies? | Notes |
|---|---|---|
| Dense 20-70B transformers | Best fit | Params dominated by MLP -> 3-bit MLP + 4-bit attention is exactly the r12 shape; large models tolerate low bits better (27B: +2.5% PPL vs 4-bit; 0.8B paid +19% vs bf16). |
| Hybrid DeltaNet / Mamba | Yes (proven here) | Keep tiny gating projections (`in_proj_a/b`, dt/A) at 8-bit - cheap and important. |
| MoE (Qwen3-MoE, Mixtral, DeepSeek-lite) | Not yet | Needs `SwitchLinear` packing and per-expert Hessians; experts see few calibration tokens each, so calibration must grow or be routing-aware. Streaming helps most here - highest-value gap. |
| Small models (<3B) | Works, weak payoff | Little redundancy; proportionally larger loss; they fit anyway. |
| VLMs | Language tower yes | Vision encoder untouched by current policy. |
| Encoder / non-causal | Yes with adapter | GPTQ is generic; only the layer forward differs. |

Caveats independent of model: GPTQ is calibration-dependent (domain shift shows first
at 3-bit - calibrate in-domain for a coding model); depth-aware policies matter (per-layer
error 0.021 -> 0.055 front to back, s4) so late layers should get more bits on any deep model.

## 10. Next steps (not started)

- Generalize `stream_gptq.py` for the user's local-LLM harness: module-mask hook,
  regex bit policy, `--target-gb` solver over per-role bits, MoE `SwitchLinear`.
- Depth-aware policy: spend the reclaimed bits on layers 40+ (per-layer error map, §4).
- Try `r10` (2-bit gate/up, ~10.5 GB) with the same gates.
- Matched-harness baselines from §6.
