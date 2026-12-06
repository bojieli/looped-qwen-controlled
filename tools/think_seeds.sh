#!/bin/bash
# Thinking-mode evals for the A3B seed-1 and seed-2 arms.
#
# The seed replications (ev_seed1.sh, seed3.sh) measured answer-only accuracy only, leaving the
# article's headline claim -- thinking-token reduction -- tested on a single seed. This fills
# that gap with the same benches, n, and 16k cap as the seed-0 thinking evals.
# GSM8K first for all four arms (largest seed-0 loop-vs-control token gap), then MATH-500.
cd /home/ubuntu/loopedqwen-src
M=models/Qwen3.6-35B-A3B-8bit
for B in gsm8k_test math500; do
  for A in loop_s1 ctrl_s1 loop_s2 ctrl_s2; do
    S=runs/v3_a3b_$A/eval/${B}_think_T2.summary.json
    [ -f "$S" ] && continue
    for try in 1 2 3; do
      .venv/bin/python -u tools/eval_suite.py --model $M \
        --checkpoint runs/v3_a3b_$A/s1b/ckpt_600.safetensors --passes 2 \
        --benches $B:150:think --out runs/v3_a3b_$A/eval --batch-size 12 \
        --think-max-tokens 16384 >> logs/think_a3b_$A.log 2>&1 && break
      sleep 30
    done
    [ -f "$S" ] && echo "OK $A $B" || echo "FAILED $A $B"
  done
done
echo "THINK SEEDS FINISHED"
