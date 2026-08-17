#!/bin/zsh
source ~/mlxwork/.venv/bin/activate
cd ~/mlxwork
for M in Qwen3.8-27B-mlx-gptq-r12 Qwen3.8-27B-mlx-4bit-community; do
  echo "=== $M arc_challenge $(date)"
  python -m mlx_lm evaluate --model $M --tasks arc_challenge --batch-size 4 --seed 0 --no-apply-chat-template --output-dir bench/$M/arc 2>&1 | grep -E '"acc|"exact|"alias|Error|Traceback'
  echo "=== $M hellaswag $(date)"
  python -m mlx_lm evaluate --model $M --tasks hellaswag --limit 500 --batch-size 4 --seed 0 --no-apply-chat-template --output-dir bench/$M/hs 2>&1 | grep -E '"acc|"exact|"alias|Error|Traceback'
  echo "=== $M winogrande $(date)"
  python -m mlx_lm evaluate --model $M --tasks winogrande --limit 500 --batch-size 4 --seed 0 --no-apply-chat-template --output-dir bench/$M/wg 2>&1 | grep -E '"acc|"exact|"alias|Error|Traceback'
  echo "=== $M mmlu $(date)"
  python -m mlx_lm evaluate --model $M --tasks mmlu --limit 10 --batch-size 4 --seed 0 --no-apply-chat-template --output-dir bench/$M/mmlu 2>&1 | grep -E '^\s*"acc,none|"alias": "mmlu"|Error|Traceback' | head -4
  echo "=== $M gsm8k $(date)"
  python -m mlx_lm evaluate --model $M --tasks gsm8k --limit 50 --batch-size 4 --seed 0 --max-tokens 384 --no-apply-chat-template --output-dir bench/$M/gsm 2>&1 | grep -E '"exact_match|"alias|Error|Traceback'
done
echo "=== SUITE DONE $(date)"
