#!/bin/bash
# Sequential local MMLU-Pro (budget) for Qwen3.5-35B control arms; waits for each adapter to be local.
cd /home/ubuntu/loopedqwen-src
M=models/Qwen3.5-35B-A3B-8bit
for r in "$@"; do
  S=runs/$r/eval_budget/mmlupro_think_T2.summary.json
  until [ -s runs/$r/s1b/ckpt_600.safetensors ] && [ -s runs/$r/eval_budget/math500_think_T2.summary.json ]; do sleep 120; done
  sleep 60
  for try in 1 2 3; do
    [ -f "$S" ] && break
    .venv/bin/python -u tools/eval_suite.py --model $M --checkpoint runs/$r/s1b/ckpt_600.safetensors \
      --passes 2 --benches mmlupro:150:think --out runs/$r/eval_budget --batch-size 12 \
      --think-max-tokens 16384 --think-budget 14336 >> logs/budget_$r.log 2>&1
    sleep 30
  done
  [ -f "$S" ] && echo "OK $r mmlupro" || echo "FAILED $r mmlupro"
done
echo "A35 LOCAL MMLU2 FINISHED"
