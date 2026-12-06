#!/bin/bash
# MATH-500 thinking at a 16k cap for stock / loop / control.
# At 8k the stock model capped on 58/150 and the control on 17/150, so accuracy there is
# partly a budget artefact. This run separates "reasons better" from "fits the budget".
cd /home/ubuntu/loopedqwen-src
while pgrep -f "eval_suite.py --model models/Qwen3.5-9B" >/dev/null; do sleep 60; done
for try in 1 2 3; do
  .venv/bin/python -u tools/eval_suite.py --model models/Qwen3.5-9B --passes 1 \
    --benches math500:150:think --out runs/v3_9b_stock/eval_16k --batch-size 8 \
    --think-max-tokens 16384 >> logs/ev_9b_stock_16k.log 2>&1 && break
  sleep 60
done
for arm in loop ctrl; do
  for try in 1 2 3; do
    .venv/bin/python -u tools/eval_suite.py --model models/Qwen3.5-9B \
      --checkpoint runs/v3_9b_$arm/s1b/ckpt_600.safetensors --passes 2 \
      --benches math500:150:think --out runs/v3_9b_$arm/eval_16k --batch-size 8 \
      --think-max-tokens 16384 >> logs/ev_9b_${arm}_16k.log 2>&1 && break
    sleep 60
  done
done
