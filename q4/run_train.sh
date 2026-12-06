#!/bin/bash
# usage (on the box): run_train.sh <oc|glm|ctrl> <seed>
# Common settings are upstream's Stage-2B command (runpod_qwen4_35b_smart.py) with steps 240 -> 120.
#   oc   : open-channel bridges only -- every LoRA frozen for the whole run (Phase A for all 120 steps)
#   glm  : GLM-5.4-style output damp gates, trainable gated first pass, shared LoRA, no entry/mixers, T=2
#   ctrl : matched single-pass LoRA control (--control-t1), same data and steps
set -x
ARM=$1; SEED=$2
OUT=/root/runs/q4_${ARM}_s${SEED}
mkdir -p $OUT /root/logs
export PYTHONPATH=/root/lq/q4:/workspace/loopedqwen-next/src:/workspace/loopedqwen-next
STEPS=120; EVERY=20
case $ARM in old|ocB|ctrl240) STEPS=240; EVERY=40 ;; esac
COMMON="--model-path /root/model --anchor-store /root/anchors_qwen4_b12 --out-dir $OUT --core-start 12 --core-end 28
  --mixer-layers 15,19,23,27 --mixer-source core_exit --coda-lora-layers 8 --gate-lora-rank 16
  --steps $STEPS --pack-len 8192 --grad-accum 4 --lr 1.0e-4 --lora-lr 2.5e-5 --gate-lr-mult 12.0 --warmup-steps 15
  --lam-kl 0.18 --lam-stop 0.04 --ret-frac 0.22 --pin-layers all --eval-every $EVERY
  --abort-check-step 60 --abort-min-loop-gain -1e9 --seed $SEED"
case $ARM in
  oc)   EXTRA="--delta-rms-match --freeze-lora-steps 120 --train-passes 2,3" ;;
  glm)  EXTRA="--glm-gate --damp-lr 5e-3 --damp-w-lr 1e-5 --train-passes 2 --select-metric nll_t2" ;;
  ctrl) EXTRA="--control-t1 --train-passes 2,3" ;;
  # --- added arms, 240 steps (upstream's full length) ---
  # old : pre-open-channel recipe: LoRAs trained from step 0, no RMS-matched deltas, no frozen phase,
  #       gate LR = base LR, anchor dropout off, two passes
  old)  EXTRA="--freeze-lora-steps 0 --gate-lr-mult 1.0 --anchor-dropout 0.0 --train-passes 2 --select-metric nll_t2"
        COMMON=${COMMON/--gate-lr-mult 12.0/} ;;
  # ocB : upstream's full open-channel recipe: Phase A 60 steps frozen LoRA, then joint, anchor dropout 0.20; two passes
  ocB)  EXTRA="--delta-rms-match --freeze-lora-steps 60 --anchor-dropout 0.20 --train-passes 2 --select-metric nll_t2" ;;
  ctrl240) EXTRA="--control-t1 --train-passes 2" ;;
esac
python3 -u /root/lq/q4/train_fp8_sft_q4.py $COMMON $EXTRA > /root/logs/train_${ARM}_s${SEED}.log 2>&1
echo "TRAIN EXIT $?" >> /root/logs/train_${ARM}_s${SEED}.log
