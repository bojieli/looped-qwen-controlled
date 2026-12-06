#!/bin/bash
# usage: seedthink.sh <9b|27b|30b> <seed>      (runs on a rented box, under /root)
#
# Seed replication of the THINKING-TOKEN result for the models that only had seed 0.
# Trains loop then ctrl with the given seed (same data, same recipe as seed 0), then runs
# thinking-mode evals at the 16k cap on the same benches and item counts as seed 0, plus the
# deterministic logit-scored MMLU-Pro so each new seed also gets an accuracy point.
set -x
M=$1; SEED=$2
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
case $M in
  9b)  DIR=models/Qwen3.5-9B;         REPO=Qwen/Qwen3.5-9B;                  B="gsm8k_test:150:think,math500:150:think";;
  27b) DIR=models/Qwen3.8-27B-8bit;   REPO=mlx-community/Qwen3.8-27B-8bit;   B="math500:150:think,mmlupro:150:think";;
  30b) DIR=models/Qwen3-30B-A3B-8bit; REPO=mlx-community/Qwen3-30B-A3B-8bit; B="gsm8k_test:150:think,math500:150:think";;
esac
for try in 1 2 3 4 5; do
  ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', local_dir='$DIR'); print('MODEL DONE')" >> logs/dl_$M.log 2>&1 && break
  sleep 30
done
grep -q "MODEL DONE" logs/dl_$M.log || { echo "DOWNLOAD FAILED"; exit 1; }
until [ -s data_gen/v3_$M/sft_train_4k_curated.jsonl ]; do sleep 30; done

for ARM in loop ctrl; do
  T=${M}_${ARM}_s${SEED}; CK=runs/v3_$T/s1b/ckpt_600.safetensors
  [ -f "$CK" ] || tools/v3_stage.sh $M $ARM 70 $SEED > logs/stage_$T.out 2>&1
  [ -f "$CK" ] || { echo "TRAIN FAILED $T"; continue; }
  for try in 1 2 3; do
    ./.venv/bin/python -u tools/eval_suite.py --model $DIR --checkpoint "$CK" --passes 2 \
      --benches "$B" --out runs/v3_$T/eval --batch-size 12 --think-max-tokens 16384 \
      >> logs/think_$T.log 2>&1 && break
    sleep 60
  done
  ./.venv/bin/python -u tools/mc_logit.py --model $DIR --checkpoint "$CK" --passes 2 --n 500 \
    --out runs/logit/$T.json --memory-limit-gb 70 >> logs/logit_$T.log 2>&1
  n=$(ls runs/v3_$T/eval/*_think_T2.summary.json 2>/dev/null | wc -l)
  echo "ARM $T finished: $n/2 think summaries"
done
echo "SEEDTHINK $M s$SEED FINISHED"
