#!/bin/bash
# usage: armthink.sh <27b|30b|9b|a3b> <loop|ctrl> <seed>     (rented box, /root)
# One arm per box: train with the given seed, then thinking evals at the 16k cap and
# logit-scored MMLU-Pro. Same recipe/benches as tools/seedthink.sh; split per arm so loop and
# ctrl of one seed run on separate boxes in parallel. The two benches are evaluated as two
# concurrent processes (96GB card) to halve eval wall-clock.
set -x
M=$1; ARM=$2; SEED=$3
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
case $M in
  9b)  DIR=models/Qwen3.5-9B;           REPO=Qwen/Qwen3.5-9B;                    B="gsm8k_test math500";;
  27b) DIR=models/Qwen3.8-27B-8bit;     REPO=mlx-community/Qwen3.8-27B-8bit;     B="math500 mmlupro";;
  30b) DIR=models/Qwen3-30B-A3B-8bit;   REPO=mlx-community/Qwen3-30B-A3B-8bit;   B="gsm8k_test math500";;
  a3b) DIR=models/Qwen3.6-35B-A3B-8bit; REPO=mlx-community/Qwen3.6-35B-A3B-8bit; B="gsm8k_test math500";;
esac
for try in 1 2 3 4 5; do
  ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', local_dir='$DIR'); print('MODEL DONE')" >> logs/dl_$M.log 2>&1 && break
  sleep 30
done
grep -q "MODEL DONE" logs/dl_$M.log || { echo "DOWNLOAD FAILED"; exit 1; }
until [ -s data_gen/v3_$M/sft_train_4k_curated.jsonl ]; do sleep 30; done
T=${M}_${ARM}_s${SEED}; CK=runs/v3_$T/s1b/ckpt_600.safetensors
[ -f "$CK" ] || tools/v3_stage.sh $M $ARM 70 $SEED > logs/stage_$T.out 2>&1
[ -f "$CK" ] || { echo "TRAIN FAILED $T"; echo "SEEDTHINK $T FINISHED"; exit 1; }
ev() { for try in 1 2 3; do
    ./.venv/bin/python -u tools/eval_suite.py --model $DIR --checkpoint "$CK" --passes 2 \
      --benches "$1:150:think" --out runs/v3_$T/eval --batch-size 8 --think-max-tokens 16384 \
      >> logs/think_${T}_$1.log 2>&1 && break
    sleep 60
  done; }
for b in $B; do ev $b & sleep 120; done; wait
./.venv/bin/python -u tools/mc_logit.py --model $DIR --checkpoint "$CK" --passes 2 --n 500 \
  --out runs/logit/$T.json --memory-limit-gb 70 >> logs/logit_$T.log 2>&1
echo "ARM $T finished: $(ls runs/v3_$T/eval/*_think_T2.summary.json 2>/dev/null | wc -l)/2 think summaries"
echo "SEEDTHINK $T FINISHED"
