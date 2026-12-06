#!/bin/bash
# After the control arms: (1) 27B reference check with the article's released adapter,
# (2) full evals for 9B (stock / loop T2 / control), (3) full evals for A3B.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "tools/ctrl_all.sh" >/dev/null; do sleep 20; done
R=models/Qwen3.8-27B-8bit; RA=models/Looped-Qwen3.8-27B-adapter/v3.1/ckpt_200.safetensors
tools/run_eval.sh $R none 1 runs/27b_eval/stock quick > logs/q_27b_stock.log 2>&1 &
tools/run_eval.sh $R $RA 2,3 runs/27b_eval/loop quick > logs/q_27b_loop.log 2>&1 &
wait
N=models/Qwen3.5-9B
tools/run_eval.sh $N none 1 runs/9b_eval/stock full > logs/f_9b_stock.log 2>&1 &
tools/run_eval.sh $N runs/9b_loop/ckpt_800.safetensors 2 runs/9b_eval/loop800 full > logs/f_9b_loop.log 2>&1 &
tools/run_eval.sh $N runs/9b_ctrl/ckpt_800.safetensors 2 runs/9b_eval/ctrl800 full > logs/f_9b_ctrl.log 2>&1 &
wait
A=models/Qwen3.6-35B-A3B-8bit
tools/run_eval.sh $A none 1 runs/a3b_eval/stock full > logs/f_a3b_stock.log 2>&1 &
tools/run_eval.sh $A runs/a3b_loop/ckpt_800.safetensors 2 runs/a3b_eval/loop800 full > logs/f_a3b_loop.log 2>&1 &
wait
tools/run_eval.sh $A runs/a3b_ctrl/ckpt_800.safetensors 2 runs/a3b_eval/ctrl800 full > logs/f_a3b_ctrl.log 2>&1
