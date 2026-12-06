#!/bin/bash
# Thinking-mode evaluation of the authors'-recipe stage-1B 9B adapters, loop vs control.
# Runs beside the local A3B training, so small batch and a modest memory cap.
cd /home/ubuntu/loopedqwen-src
B="gsm8k_test:150:think,math500:150:think"
for arm in loop ctrl; do
  for try in 1 2 3; do
    .venv/bin/python -u tools/eval_suite.py --model models/Qwen3.5-9B \
      --checkpoint runs/v3_9b_$arm/s1b/ckpt_600.safetensors --passes 2 \
      --benches "$B" --out runs/v3_9b_$arm/eval_s1b --batch-size 12 \
      --think-max-tokens 8192 >> logs/ev_9b_${arm}_s1b.log 2>&1 && break
    sleep 60
  done
done
