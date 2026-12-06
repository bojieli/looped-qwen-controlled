#!/bin/bash
# Local overnight chain: once the seed-1/2 thinking evals finish, train further A3B seeds
# (3, then 4), loop and ctrl, and evaluate each with the same thinking benches + logit MMLU-Pro.
# The A3B is the only model where looping shows a robust extra token saving, so more seeds here
# are the highest-value use of the local GPU. One job at a time (OOM lessons).
cd /home/ubuntu/loopedqwen-src
until grep -q "THINK80 FINISHED" logs/think80.out 2>/dev/null; do sleep 60; done
M=models/Qwen3.6-35B-A3B-8bit
for SEED in 3 4; do
  for ARM in loop ctrl; do
    T=a3b_${ARM}_s${SEED}; CK=runs/v3_$T/s1b/ckpt_600.safetensors
    [ -f "$CK" ] || tools/v3_stage.sh a3b $ARM 62 $SEED > logs/stage_$T.out 2>&1
    [ -f "$CK" ] || { echo "TRAIN FAILED $T"; continue; }
    for try in 1 2 3; do
      .venv/bin/python -u tools/eval_suite.py --model $M --checkpoint "$CK" --passes 2 \
        --benches gsm8k_test:150:think,math500:150:think --out runs/v3_$T/eval --batch-size 12 \
        --think-max-tokens 16384 >> logs/think_$T.log 2>&1 && break
      sleep 60
    done
    .venv/bin/python -u tools/mc_logit.py --model $M --checkpoint "$CK" --passes 2 --n 500 \
      --out runs/logit/$T.json --memory-limit-gb 60 >> logs/logit_$T.log 2>&1
    echo "ARM $T finished: $(ls runs/v3_$T/eval/*_think_T2.summary.json 2>/dev/null | wc -l)/2 think summaries"
  done
done
echo "LOCAL SEED34 FINISHED"
