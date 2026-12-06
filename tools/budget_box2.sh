#!/bin/bash
# usage: budget_box2.sh <a3b|30b> <run> [run ...]   -- sequential replacement for budget_box.sh:
# two 8-bit model copies do not fit an 80GB card. Waits for any eval already running, then
# evaluates every run without a summary, one at a time (eval_suite resumes from its jsonl).
M=$1; shift
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
case $M in
  30b) DIR=models/Qwen3-30B-A3B-8bit;   REPO=mlx-community/Qwen3-30B-A3B-8bit;;
  a3b) DIR=models/Qwen3.6-35B-A3B-8bit; REPO=mlx-community/Qwen3.6-35B-A3B-8bit;;
esac
while pgrep -f "snapshot_download|eval_suite.py" > /dev/null; do sleep 20; done
./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', local_dir='$DIR'); print('MODEL DONE')" >> logs/dl_$M.log 2>&1
for r in "$@"; do
  for try in 1 2 3; do
    [ -f runs/$r/eval_budget/math500_think_T2.summary.json ] && break
    ./.venv/bin/python -u tools/eval_suite.py --model $DIR --checkpoint runs/$r/s1b/ckpt_600.safetensors \
      --passes 2 --benches "math500:150:think" --out runs/$r/eval_budget --batch-size 12 \
      --think-max-tokens 16384 --think-budget 14336 >> logs/budget_$r.log 2>&1
    sleep 30
  done
done
echo "BUDGET $(ls runs/*/eval_budget/math500_think_T2.summary.json 2>/dev/null | wc -l)/$# summaries"
echo "BUDGET BOX FINISHED"
