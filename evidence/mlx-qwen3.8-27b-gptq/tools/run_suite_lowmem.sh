#!/bin/zsh
# Low-RAM continuation of run_suite.sh: only the r12 model, batch-size 1, capped MLX memory,
# small concurrent-decode width. Skips tasks whose output dir already has a result.
source ~/mlxwork/.venv/bin/activate
cd ~/mlxwork
M=Qwen3.8-27B-mlx-gptq-r12
E="python bench/eval_lowmem.py --mem-gb 15 --completion-bs 4 --model $M --batch-size 1 --seed 0 --no-apply-chat-template"
run() { # name taskargs...
  local name=$1; shift
  if ls bench/$M/$name/eval_* >/dev/null 2>&1; then echo "=== $M $name already done"; return; fi
  echo "=== $M $name $(date)"
  eval $E "$@" --output-dir bench/$M/$name 2>&1 | grep -E '"acc|"exact|"alias|Error|Traceback|MemoryError'
}
run arc  --tasks arc_challenge
run hs   --tasks hellaswag --limit 500
run wg   --tasks winogrande --limit 500
run mmlu --tasks mmlu --limit 10
run gsm  --tasks gsm8k --limit 50 --max-tokens 384
echo "=== SUITE DONE $(date)"
