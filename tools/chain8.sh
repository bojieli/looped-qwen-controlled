#!/bin/bash
# Owed stock baselines, each alone on the GPU: 27B thinking reference, then A3B full eval.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "bash tools/chain5.sh" >/dev/null; do sleep 20; done
.venv/bin/python -u tools/eval_suite.py --model models/Qwen3.8-27B-8bit --passes 1 --benches mmlupro:100:think,math500:100:think --out runs/27b_eval/stock --batch-size 24 --think-max-tokens 8192 > logs/t_27b_stock2.log 2>&1
tools/run_eval.sh models/Qwen3.6-35B-A3B-8bit none 1 runs/a3b_eval/stock full > logs/f_a3b_stock2.log 2>&1
