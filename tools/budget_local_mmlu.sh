#!/bin/bash
# Local half of the thinking-budget re-score: GSM8K for all 14 arms, then MATH-500 for A3B seed 3.
cd /home/ubuntu/loopedqwen-src
A3B=models/Qwen3.6-35B-A3B-8bit; B30=models/Qwen3-30B-A3B-8bit
ev() { # ev <model> <run> <bench>
  local S=runs/$2/eval_budget/${3}_think_T2.summary.json
  [ -f "$S" ] && return
  for try in 1 2 3; do
    .venv/bin/python -u tools/eval_suite.py --model $1 --checkpoint runs/$2/s1b/ckpt_600.safetensors \
      --passes 2 --benches $3:150:think --out runs/$2/eval_budget --batch-size 12 \
      --think-max-tokens 16384 --think-budget 14336 >> logs/budget_$2.log 2>&1 && break
    sleep 30
  done
  [ -f "$S" ] && echo "OK $2 $3" || echo "FAILED $2 $3"
}
sa() { for s in "" _s1 _s2 _s3 _s4; do ev $A3B v3_a3b_loop$s mmlupro; done; }
sb() { for s in "" _s1 _s2 _s3 _s4; do ev $A3B v3_a3b_ctrl$s mmlupro; done; }
sa & sleep 90; sb & wait
echo "BUDGET LOCAL FINISHED"
