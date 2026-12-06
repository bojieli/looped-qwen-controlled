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
sa() { for r in v3_a3b_loop_s3 v3_a3b_ctrl_s3 v3_a3b_loop v3_a3b_ctrl v3_a3b_loop_s1 v3_a3b_ctrl_s1 v3_a3b_loop_s2 v3_a3b_ctrl_s2; do ev $A3B $r gsm8k_test; done; ev $A3B v3_a3b_loop_s3 math500; }
sb() { for r in v3_30b_loop v3_30b_ctrl v3_30b_loop_s1 v3_30b_ctrl_s1 v3_30b_loop_s2 v3_30b_ctrl_s2; do ev $B30 $r gsm8k_test; done; ev $A3B v3_a3b_ctrl_s3 math500; }
sa & sleep 90; sb & wait
echo "BUDGET LOCAL FINISHED"
