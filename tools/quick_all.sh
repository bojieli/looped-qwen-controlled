#!/bin/bash
cd /home/ubuntu/loopedqwen-src
A=models/Qwen3.6-35B-A3B-8bit; N=models/Qwen3.5-9B
tools/run_eval.sh $A none 1 runs/a3b_eval/stock quick > logs/q_a3b_stock.log 2>&1 &
tools/run_eval.sh $A runs/a3b_loop/ckpt_800.safetensors 2,3 runs/a3b_eval/loop800 quick > logs/q_a3b_loop.log 2>&1 &
wait
tools/run_eval.sh $N none 1 runs/9b_eval/stock quick > logs/q_9b_stock.log 2>&1 &
tools/run_eval.sh $N runs/9b_loop/ckpt_800.safetensors 2,3 runs/9b_eval/loop800 quick > logs/q_9b_loop.log 2>&1 &
wait
