#!/bin/bash
# Remaining modes for the authors'-recipe stage-1B 9B adapters: bare (latent compute) and
# direct (no thinking). Runs after tools/ev_9b_s1b.sh, beside whatever else holds the GPU.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "eval_suite.py --model models/Qwen3.5-9B" >/dev/null; do sleep 60; done
BARE="gsm8k_test:500:bare,math500:500:bare,mmlupro:500:bare"
DIR="math500:200:direct,humaneval:164:direct,lc_test:150:direct,mmlupro:200:direct"
for arm in loop ctrl; do
  for try in 1 2 3; do
    .venv/bin/python -u tools/eval_suite.py --model models/Qwen3.5-9B \
      --checkpoint runs/v3_9b_$arm/s1b/ckpt_600.safetensors --passes 2 \
      --benches "$BARE,$DIR" --out runs/v3_9b_$arm/eval_s1b --batch-size 12 \
      --direct-max-tokens 2048 \
      >> logs/ev_9b_${arm}_rest.log 2>&1 && break
    sleep 60
  done
done
