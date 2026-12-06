#!/bin/bash
# MoE head-to-head: Qwen3.6-35B-A3B stock vs authors'-recipe loop vs matched no-loop control.
#
# Thinking mode uses a 16384-token cap, not 8192. At 8k the stock 9B truncated on 58/150
# MATH-500 problems and scored 59.3%; at 16k the same model scores 77.3%. An 8k cap therefore
# measures "fits in the budget" as much as "reasons correctly", and flatters any arm trained
# to be brief. Every A3B arm gets the larger budget from the start.
cd /home/ubuntu/loopedqwen-src
THINK="gsm8k_test:150:think,math500:150:think"
DIR="math500:200:direct,humaneval:164:direct,lc_test:150:direct,mmlupro:200:direct"
BARE="gsm8k_test:500:bare,math500:500:bare,mmlupro:500:bare"
M=models/Qwen3.6-35B-A3B-8bit

run() {  # run <log> <args...>
  local log=$1; shift
  for try in 1 2 3; do
    .venv/bin/python -u tools/eval_suite.py --model $M "$@" >> "$log" 2>&1 && return 0
    sleep 60
  done
  echo "FAILED after 3 tries: $*" >> "$log"
}

# thinking first: it is the headline comparison
run logs/eva_stock_think.log --passes 1 --benches "$THINK" --out runs/v3_a3b_stock/eval \
    --batch-size 8 --think-max-tokens 16384
for arm in loop ctrl; do
  run logs/eva_${arm}_think.log --checkpoint runs/v3_a3b_$arm/s1b/ckpt_600.safetensors --passes 2 \
      --benches "$THINK" --out runs/v3_a3b_$arm/eval --batch-size 8 --think-max-tokens 16384
done
# then non-thinking and the answer-only probe
run logs/eva_stock_rest.log --passes 1 --benches "$DIR,$BARE" --out runs/v3_a3b_stock/eval \
    --batch-size 12 --direct-max-tokens 2048
for arm in loop ctrl; do
  run logs/eva_${arm}_rest.log --checkpoint runs/v3_a3b_$arm/s1b/ckpt_600.safetensors --passes 2 \
      --benches "$DIR,$BARE" --out runs/v3_a3b_$arm/eval --batch-size 12 --direct-max-tokens 2048
done
echo "A3B EVAL DONE" >> logs/eva_stock_think.log
