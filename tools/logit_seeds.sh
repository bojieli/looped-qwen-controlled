#!/bin/bash
# Logit-score every A3B seed arm. Seed variance is the open question and logit scoring is the
# clean measurement, so this is the combination that matters: does the +8.0 deterministic effect
# hold across independent training runs, or was seed 0 lucky?
cd /home/ubuntu/loopedqwen-src
for arm in loop_s1 ctrl_s1 loop_s2 ctrl_s2; do
  ck=runs/v3_a3b_${arm}/s1b/ckpt_600.safetensors
  out=runs/logit/a3b_${arm}.json
  [ -f "$ck" ] || { echo "skip $arm (no checkpoint yet)"; continue; }
  [ -f "$out" ] && { echo "skip $arm (scored)"; continue; }
  echo "== a3b_$arm"
  for try in 1 2; do
    .venv/bin/python -u tools/mc_logit.py --model models/Qwen3.6-35B-A3B-8bit \
      --checkpoint "$ck" --passes 2 --n 500 --out "$out" --memory-limit-gb 60 \
      >> logs/logit_a3b_${arm}.log 2>&1 && break
    sleep 30
  done
done
echo "SEED LOGIT DONE"
