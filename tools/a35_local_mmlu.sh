#!/bin/bash
# Local: download Qwen3.5-35B, then MMLU-Pro thinking evals (budget) for every a35 arm whose adapter is local.
cd /home/ubuntu/loopedqwen-src
M=models/Qwen3.5-35B-A3B-8bit
for try in 1 2 3 4 5; do
  .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen3.5-35B-A3B-8bit', local_dir='$M'); print('MODEL DONE')" >> logs/dl_a35_local.log 2>&1 && break
  sleep 30
done
ev() { # ev <run>
  local S=runs/$1/eval_budget/mmlupro_think_T2.summary.json
  [ -f "$S" ] && return
  for try in 1 2 3; do
    .venv/bin/python -u tools/eval_suite.py --model $M --checkpoint runs/$1/s1b/ckpt_600.safetensors \
      --passes 2 --benches mmlupro:150:think --out runs/$1/eval_budget --batch-size 12 \
      --think-max-tokens 16384 --think-budget 14336 >> logs/budget_$1.log 2>&1 && break
    sleep 30
  done
  [ -f "$S" ] && echo "OK $1 mmlupro" || echo "FAILED $1 mmlupro"
}
( ev v3_a35_loop; ev v3_a35_loop_s1 ) & sleep 90
( ev v3_a35_ctrl_s1; until [ -s runs/v3_a35_ctrl/s1b/ckpt_600.safetensors ] && ! pgrep -f "[w]atch5.sh" >/dev/null; do sleep 120; done; ev v3_a35_ctrl ) &
wait; echo "A35 LOCAL MMLU FINISHED"
