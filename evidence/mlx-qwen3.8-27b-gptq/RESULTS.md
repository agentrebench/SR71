# Qwen3.8-27B on a 24 GB M5 MacBook — SR71-style GPTQ (r12) vs stock MLX 4-bit

All measurements on this machine (mlx 0.32 / mlx-lm 0.31.3), 2026-08-16.

## Head-to-head (both models measured locally)

| | ours: gptq-r12 | mlx-community 4-bit | delta |
|---|---|---|---|
| On-disk size | **12.31 GB** | 16.05 GB | −23% |
| Bits/weight (effective) | ~3.5 (3-bit g64 MLP/DeltaNet, 4-bit attn/embed/lm_head, 8-bit tiny in_proj) | 4-bit RTN g64 | |
| wikitext-2 PPL (20×2048 tok, `eval_ppl.py`) | 6.948 | 6.775 | +0.17 (+2.5%) |
| Peak memory during PPL eval | 15.9 GB | 18.75 GB | −2.9 GB |
| Decode speed (batch 1) | 9.7 tok/s | 8.4 tok/s | +15% |
| bf16 reference | not runnable on 24 GB (55.6 GB weights) | | |

## Downstream tasks — gptq-r12 (lm-eval via `mlx_lm evaluate`, 0-shot, seed 0, no chat template)

| Task | n | metric | score |
|---|---|---|---|
| ARC-Challenge | 1172 (full) | acc / acc_norm | 0.561 ± 0.015 / **0.580 ± 0.014** |
| HellaSwag | 500 | acc / acc_norm | 0.582 ± 0.022 / **0.744 ± 0.020** |
| WinoGrande | 500 | acc | **0.776 ± 0.019** |
| MMLU | 570 (10/subject × 57) | acc | **0.840 ± 0.015** (STEM 0.779, humanities 0.877, social sci —, other 0.854) |
| GSM8K | 50 | exact_match strict / flexible | **0.82 ± 0.055 / 0.84 ± 0.052** |

The community 4-bit model was NOT run on these tasks locally: at 16 GB of weights it
already peaked at 18.75 GB in the PPL eval and the generation task OOM-rebooted the
machine once (see below); no published lm-eval numbers exist for it or for the
official Qwen3.8-27B card on these tasks (Qwen reports GPQA-Diamond 89.2, LiveCodeBench
v6 90.3, SWE-bench Pro 61.7, etc. — reasoning-mode agentic evals, not comparable).
So the task table is a single-model quality floor, and the PPL row is the only
quantization-vs-quantization comparison.

## Reading the numbers

- r12 gives up ~2.5% PPL vs stock 4-bit for 3.7 GB less disk and ~3 GB less peak
  RAM — the difference between "fits with a browser open" and "does not" on 24 GB.
- MMLU 0.84 and GSM8K 0.82 strict at 0-shot on a 3.5-bit model indicate no
  catastrophic degradation from the 3-bit MLP/DeltaNet projections; small-n
  stderrs (±0.05 on GSM8K) mean sub-5-point differences are not resolvable here.

## Ops note (why the first suite run crashed)

`mlx_lm evaluate` ignores `--batch-size` for generation tasks; `batch_generate`
decodes 32 sequences concurrently. On this hybrid model that is 32 × (75 MB
DeltaNet state + attention KV) on top of the weights → OOM reboot on 24 GB.
`bench/eval_lowmem.py` caps MLX memory (`mx.set_memory_limit`) and forces
`completion_batch_size=4`, `prefill_batch_size=1`; `run_suite_lowmem.sh` uses it.
GSM8K (50 problems, 384 max tokens) then took 10 min with <0.5 GB swap.

## Files
- `bench/Qwen3.8-27B-mlx-gptq-r12/{arc,hs,wg,mmlu,gsm}/eval_*` — raw lm-eval outputs
- `bench/suite.log` — run log; `bench/eval_lowmem.py`, `bench/run_suite_lowmem.sh`
- `Qwen3.8-27B-mlx-gptq-r12/quantization_report.json` — per-layer GPTQ report
- `stream_gptq.py`, `eval_ppl.py` — quantizer and PPL harness
