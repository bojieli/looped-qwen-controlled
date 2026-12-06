#!/bin/bash
# Inference-time ablation: the trained loop adapter with every cross-pass gate zeroed, so pass 2
# never sees pass 1. If the token saving survives, it was never recurrence. Two disjoint streams.
cd /home/ubuntu/loopedqwen-src
M=models/Qwen3.6-35B-A3B-8bit
ev() { # ev <suffix> <bench>
  local r=v3_a3b_loopnolink$1 b=$2; local S=runs/$r/eval_budget/${b}_think_T2.summary.json
  for try in 1 2 3; do
    [ -f "$S" ] && break
    .venv/bin/python -u tools/eval_suite.py --model $M --checkpoint runs/$r/s1b/ckpt_600.safetensors \
      --passes 2 --benches $b:150:think --out runs/$r/eval_budget --batch-size 12 \
      --think-max-tokens 16384 --think-budget 14336 >> logs/budget_${r}_$b.log 2>&1
    sleep 20
  done
  [ -f "$S" ] && echo "OK $r $b" || echo "FAILED $r $b"
}
( ev "" gsm8k_test; ev _s1 gsm8k_test; ev "" math500 ) &
sleep 60
( ev _s3 gsm8k_test; ev _s3 math500; ev _s1 math500 ) &
wait; echo "NOLINK FINISHED"
