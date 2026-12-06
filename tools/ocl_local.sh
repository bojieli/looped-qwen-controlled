#!/bin/bash
# usage: ocl_local.sh <seed>   -- Qwen3.6-35B, old loop schedule + open-channel connectors; train then budget evals (local GPU).
cd /home/ubuntu/loopedqwen-src; SEED=${1:-0}; SFX=""; [ "$SEED" != 0 ] && SFX="_s$SEED"
T=a3b_ocl$SFX; CK=runs/v3_$T/s1b/ckpt_600.safetensors
[ -f "$CK" ] || tools/v3_stage.sh a3b ocl 70 $SEED > logs/stage_$T.out 2>&1
[ -f "$CK" ] || { echo "TRAIN FAILED $T"; exit 1; }
for b in gsm8k_test math500 mmlupro; do for try in 1 2 3; do
  [ -f runs/v3_$T/eval_budget/${b}_think_T2.summary.json ] && break
  .venv/bin/python -u tools/eval_suite.py --model models/Qwen3.6-35B-A3B-8bit --checkpoint $CK --passes 2 --benches "$b:150:think" \
    --out runs/v3_$T/eval_budget --batch-size 12 --think-max-tokens 16384 --think-budget 14336 >> logs/think_v3_${T}_$b.log 2>&1; sleep 20; done; done
echo "OCL $T FINISHED"
