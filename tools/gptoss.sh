#!/bin/bash
# usage: gptoss.sh <loop|ctrl> [seed]      (rented box, /root)
# gpt-oss-20b: train one arm (thinking-only, public data), then thinking evals with the
# Qwen-docs-style thinking budget. The ctrl box also evaluates the stock model.
set -x
ARM=$1; SEED=${2:-0}
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
DIR=models/gpt-oss-20b-MXFP4-Q8
for try in 1 2 3 4 5; do
  ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/gpt-oss-20b-MXFP4-Q8', local_dir='$DIR'); print('MODEL DONE')" >> logs/dl_gptoss.log 2>&1 && break
  sleep 30
done
until [ -s data_gen/v3_80b/sft_train_4k_curated.jsonl ]; do sleep 30; done
SFX=""; [ "$SEED" != 0 ] && SFX="_s$SEED"
T=gptoss_${ARM}$SFX; CK=runs/v3_$T/s1b/ckpt_600.safetensors
ev() { # ev <outdir> <bench> [ckpt args...]
  local o=$1 b=$2; shift 2
  for try in 1 2 3; do
    [ -f $o/${b}_think_T$P.summary.json ] && break
    ./.venv/bin/python -u tools/eval_suite.py --model $DIR "$@" --passes $P \
      --benches "$b:150:think" --out $o --batch-size 12 --think-max-tokens 16384 \
      --think-budget 14336 >> logs/think_$(basename $(dirname $o))_$b.log 2>&1
    sleep 20
  done; }
if [ "$ARM" = ctrl ] && [ "$SEED" = 0 ]; then   # stock baseline runs beside training (12GB model)
  ( P=1; for b in gsm8k_test math500; do ev runs/gptoss_stock/eval_budget $b; done ) &
fi
[ -f "$CK" ] || tools/v3_stage.sh gptoss $ARM 60 $SEED > logs/stage_$T.out 2>&1
[ -f "$CK" ] || { echo "TRAIN FAILED $T"; echo "GPTOSS $T FINISHED"; exit 1; }
P=2
for b in gsm8k_test math500; do ev runs/v3_$T/eval_budget $b --checkpoint $CK & sleep 60; done; wait
echo "ARM $T finished: $(ls runs/v3_$T/eval_budget/*_think_T2.summary.json 2>/dev/null | wc -l)/2 think summaries"
echo "GPTOSS $T FINISHED"
