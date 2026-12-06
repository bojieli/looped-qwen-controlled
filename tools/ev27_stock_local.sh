#!/bin/bash
# 27B stock thinking baseline, on the local card (the fastest one, and it already has the model).
# Resumed from the A100's partial run (96/150 MATH-500). Stock emits ~7.3k thinking tokens per
# item at the 16k cap, which is why this is the slowest arm of the four and worth the fast GPU.
cd /home/ubuntu/loopedqwen-src
for try in 1 2 3; do
  .venv/bin/python -u tools/eval_suite.py --model models/Qwen3.8-27B-8bit --passes 1 \
    --benches math500:150:think,mmlupro:150:think --out runs/e27/stock \
    --batch-size 12 --think-max-tokens 16384 >> logs/e27_stock_local.log 2>&1 && break
  sleep 60
done
echo "27B STOCK DONE" >> logs/e27_stock_local.log
