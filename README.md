# SR71-MLX

Port of SR71's compression discipline (streaming-teacher quantization, per-role
precision selection, fidelity gates) to Apple Silicon via MLX.

First result: Qwen3.8-27B (55.6 GB bf16) → **12.31 GB** mixed 3/4/8-bit GPTQ model that
loads with stock `mlx_lm`, at +2.5% wikitext-2 PPL vs the 16 GB mlx-community 4-bit
build, ~3 GB less peak RAM, 15% faster decode on a 24 GB M5 MacBook.
0-shot: MMLU 0.840, GSM8K 0.82, WinoGrande 0.776, HellaSwag 0.744 (acc_norm), ARC-c 0.580 (acc_norm).

- **Read first:** [`docs/MLX_SR71.md`](docs/MLX_SR71.md) — method, ablation, results, assessment, ops findings.
- **Evidence:** [`evidence/mlx-qwen3.8-27b-gptq/`](evidence/mlx-qwen3.8-27b-gptq/) — quantizer and harness
  scripts (`tools/`), raw lm-eval outputs and per-tensor GPTQ report (`results/`), run logs (`logs/`),
  `RESULTS.md`, `SHA256SUMS`.

Model weights are not in this repo (workdir `~/mlxwork` on the build machine).
The CUDA/GB10 SR71 work lives in the main SR71 repository.
