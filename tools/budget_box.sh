#!/bin/bash
# usage: budget_box.sh <a3b|30b> <run> [run ...]      (rented box, /root)
# Re-score MATH-500 thinking with the Qwen-docs thinking budget for the given runs
# (adapters pushed beforehand), two concurrent eval streams. Output: runs/<run>/eval_budget.
set -x
M=$1; shift
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
case $M in
  30b) DIR=models/Qwen3-30B-A3B-8bit;   REPO=mlx-community/Qwen3-30B-A3B-8bit;;
  a3b) DIR=models/Qwen3.6-35B-A3B-8bit; REPO=mlx-community/Qwen3.6-35B-A3B-8bit;;
esac
for try in 1 2 3 4 5; do
  ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', local_dir='$DIR'); print('MODEL DONE')" >> logs/dl_$M.log 2>&1 && break
  sleep 30
done
ev() { for try in 1 2 3; do
    ./.venv/bin/python -u tools/eval_suite.py --model $DIR --checkpoint runs/$1/s1b/ckpt_600.safetensors \
      --passes 2 --benches "$2:150:think" --out runs/$1/eval_budget --batch-size 12 \
      --think-max-tokens 16384 --think-budget 14336 >> logs/budget_$1.log 2>&1 && break
    sleep 60
  done; }
stream() { for r in "$@"; do ev $r math500; done; }
A=(); B=(); i=0
for r in "$@"; do if [ $((i % 2)) -eq 0 ]; then A+=($r); else B+=($r); fi; i=$((i+1)); done
stream "${A[@]}" & sleep 120; stream "${B[@]}" & wait
echo "BUDGET $(ls runs/*/eval_budget/math500_think_T2.summary.json 2>/dev/null | wc -l)/$# summaries"
echo "BUDGET BOX FINISHED"
