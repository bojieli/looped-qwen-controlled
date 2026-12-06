#!/bin/bash
# Stock Qwen3.6-35B under the thinking budget (same settings as every arm), locally: two benches in parallel, then the third.
cd /home/ubuntu/loopedqwen-src
ev() { local b=$1; for try in 1 2; do [ -f runs/a3b_stock/eval_budget/${b}_think_T1.summary.json ] && break
  .venv/bin/python -u tools/eval_suite.py --model models/Qwen3.6-35B-A3B-8bit --passes 1 --benches "$b:150:think" \
    --out runs/a3b_stock/eval_budget --batch-size 12 --think-max-tokens 16384 --think-budget 14336 >> logs/think_a3b_stock_${b}_T1.log 2>&1; sleep 10; done; }
ev gsm8k_test & ev math500 & wait
ev mmlupro
echo "STOCK A3B FINISHED"
