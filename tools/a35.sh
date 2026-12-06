#!/bin/bash
# usage: a35.sh <loop|ctrl> [seed]      (rented box, /root)
# Qwen3.5-35B-A3B: same architecture and recipe as the Qwen3.6 A3B runs, previous checkpoint.
# Train one arm, then thinking evals with the thinking budget, one at a time (80GB cards hold
# one copy). The seed-0 ctrl box also evaluates the stock model afterwards.
set -x
ARM=$1; SEED=${2:-0}
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
DIR=models/Qwen3.5-35B-A3B-8bit
for try in 1 2 3 4 5; do
  ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen3.5-35B-A3B-8bit', local_dir='$DIR'); print('MODEL DONE')" >> logs/dl_a35.log 2>&1 && break
  sleep 30
done
until [ -s data_gen/v3_a3b/sft_train_4k_curated.jsonl ]; do sleep 30; done
SFX=""; [ "$SEED" != 0 ] && SFX="_s$SEED"
T=a35_${ARM}$SFX; CK=runs/v3_$T/s1b/ckpt_600.safetensors
ev() { # ev <outdir> <bench> <passes> [ckpt args...]
  local o=$1 b=$2 P=$3; shift 3
  for try in 1 2 3; do
    [ -f $o/${b}_think_T$P.summary.json ] && break
    ./.venv/bin/python -u tools/eval_suite.py --model $DIR "$@" --passes $P \
      --benches "$b:150:think" --out $o --batch-size 12 --think-max-tokens 16384 \
      --think-budget 14336 >> logs/think_$(basename $(dirname $o))_$b.log 2>&1
    sleep 20
  done; }
[ -f "$CK" ] || tools/v3_stage.sh a35 $ARM 70 $SEED > logs/stage_$T.out 2>&1
[ -f "$CK" ] || { echo "TRAIN FAILED $T"; echo "A35 $T FINISHED"; exit 1; }
for b in gsm8k_test math500; do ev runs/v3_$T/eval_budget $b 2 --checkpoint $CK; done
if [ "$ARM" = ctrl ] && [ "$SEED" = 0 ]; then
  for b in gsm8k_test math500; do ev runs/a35_stock/eval_budget $b 1; done
fi
echo "ARM $T finished: $(ls runs/v3_$T/eval_budget/*_think_T2.summary.json 2>/dev/null | wc -l)/2 think summaries"
echo "A35 $T FINISHED"
