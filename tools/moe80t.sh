#!/bin/bash
# usage: moe80t.sh <loop|ctrl>      (rented box, /root)
# Qwen3-Next-80B-A3B-Thinking retrained THINKING-ONLY (v3_stage.sh 80bt), then evaluated in
# thinking mode only -- its only mode. No answer-only, no non-thinking, no logit scoring.
set -x
ARM=$1
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
M=models/Qwen3-Next-80B-A3B-Thinking-4bit
for try in 1 2 3 4 5; do
  ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen3-Next-80B-A3B-Thinking-4bit', local_dir='$M'); print('MODEL DONE')" >> logs/dl_80b.log 2>&1 && break
  sleep 30
done
grep -q "MODEL DONE" logs/dl_80b.log || { echo "DOWNLOAD FAILED"; exit 1; }
until [ -s data_gen/v3_80b/sft_train_4k_curated.jsonl ]; do sleep 30; done
T=80bt_$ARM; CK=runs/v3_$T/s1b/ckpt_600.safetensors
[ -f "$CK" ] || tools/v3_stage.sh 80bt $ARM 68 > logs/stage_$T.out 2>&1
[ -f "$CK" ] || { echo "TRAIN FAILED $T"; echo "SEEDTHINK 80bt $ARM FINISHED"; exit 1; }
for try in 1 2 3; do
  ./.venv/bin/python -u tools/eval_suite.py --model $M --checkpoint "$CK" --passes 2 \
    --benches gsm8k_test:150:think,math500:150:think --out runs/v3_$T/eval --batch-size 8 \
    --think-max-tokens 16384 >> logs/think_$T.log 2>&1 && break
  sleep 60
done
echo "ARM $T finished: $(ls runs/v3_$T/eval/*_think_T2.summary.json 2>/dev/null | wc -l)/2 think summaries"
echo "SEEDTHINK 80bt $ARM FINISHED"
