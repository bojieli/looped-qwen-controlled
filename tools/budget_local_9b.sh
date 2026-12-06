#!/bin/bash
# Thinking-budget re-score of the dense 9B (3 seeds, both arms), one stream, alongside other local jobs.
cd /home/ubuntu/loopedqwen-src
M=models/Qwen3.5-9B
for b in math500 gsm8k_test; do for s in "" _s1 _s2; do for a in loop ctrl; do
  r=v3_9b_${a}$s; S=runs/$r/eval_budget/${b}_think_T2.summary.json
  for try in 1 2 3; do
    [ -f "$S" ] && break
    .venv/bin/python -u tools/eval_suite.py --model $M --checkpoint runs/$r/s1b/ckpt_600.safetensors \
      --passes 2 --benches $b:150:think --out runs/$r/eval_budget --batch-size 12 \
      --think-max-tokens 16384 --think-budget 14336 >> logs/budget_$r.log 2>&1
    sleep 20
  done
  [ -f "$S" ] && echo "OK $r $b" || echo "FAILED $r $b"
done; done; done
echo "BUDGET 9B FINISHED"
