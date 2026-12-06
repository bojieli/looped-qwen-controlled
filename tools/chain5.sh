#!/bin/bash
# Replaces chain3/chain4 (three concurrent 9B evals OOM'd). Every eval is resumable, so each is retried once.
cd /home/ubuntu/loopedqwen-src
r() { "$@" || { sleep 20; "$@"; }; }   # retry once
N=models/Qwen3.5-9B; A=models/Qwen3.6-35B-A3B-8bit
R=models/Qwen3.8-27B-8bit; RA=models/Looped-Qwen3.8-27B-adapter/v3.1/ckpt_200.safetensors
set -o pipefail
r tools/run_eval.sh $N runs/9b_ctrl/ckpt_800.safetensors 2 runs/9b_eval/ctrl800 full > logs/f_9b_ctrl2.log 2>&1 &
while pgrep -f "checkpoint runs/9b_loop/ckpt_800" >/dev/null; do sleep 20; done
wait
r tools/run_eval.sh $N runs/9b_loop/ckpt_800.safetensors 2 runs/9b_eval/loop800 full > logs/f_9b_loop2.log 2>&1
r tools/run_eval.sh $A none 1 runs/a3b_eval/stock full > logs/f_a3b_stock.log 2>&1 &
r tools/run_eval.sh $A runs/a3b_loop/ckpt_800.safetensors 2 runs/a3b_eval/loop800 full > logs/f_a3b_loop.log 2>&1 &
wait
r tools/run_eval.sh $A runs/a3b_ctrl/ckpt_800.safetensors 2 runs/a3b_eval/ctrl800 full > logs/f_a3b_ctrl.log 2>&1
B="mmlupro:100:think,math500:100:think"
r .venv/bin/python -u tools/eval_suite.py --model $R --passes 1 --benches $B --out runs/27b_eval/stock --batch-size 24 --think-max-tokens 8192 > logs/t_27b_stock.log 2>&1 &
r .venv/bin/python -u tools/eval_suite.py --model $R --checkpoint $RA --passes 3,2 --benches $B --out runs/27b_eval/loop --batch-size 24 --think-max-tokens 8192 > logs/t_27b_loop.log 2>&1 &
wait
