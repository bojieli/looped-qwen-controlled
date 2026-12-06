#!/bin/bash
# usage (on the box): run_train.sh <ctrl|old|ocB|glm> <seed>     -- 240 steps, same data/rank for every arm
#   ctrl : matched single-pass LoRA control (--control-t1)
#   old  : pre-open-channel recipe: LoRAs trained from step 0, no RMS-matched deltas, no frozen phase, gate LR = base LR,
#          anchor dropout 0, two passes
#   ocB  : upstream's full open-channel recipe: 60 frozen-LoRA steps then joint, anchor dropout 0.20, two passes
#   glm  : GLM-5.4-style output damp gates, trainable gated first pass, shared LoRA, no entry/mixers, two passes
# Deviation from the earlier Qwen4 runs: --lam-stop 0.0 (was 0.04). That term pulls P(</think>) toward the stock teacher at
# every thinking position, i.e. it resists learning shorter reasoning; upstream's own plan doc specifies 0.0 for this purpose.
set -x
ARM=$1; SEED=$2
OUT=/root/runs/q4c_${ARM}_s${SEED}
mkdir -p $OUT /root/logs
export PYTHONPATH=/root/lq/q4:/workspace/loopedqwen-next/src:/workspace/loopedqwen-next
COMMON="--model-path /root/model --anchor-store /root/anchors_qwen4_b12 --out-dir $OUT --core-start 12 --core-end 28
  --mixer-layers 15,19,23,27 --mixer-source core_exit --coda-lora-layers 8 --gate-lora-rank 16
  --steps 240 --pack-len 8192 --grad-accum 4 --lr 1.0e-4 --lora-lr 2.5e-5 --warmup-steps 15
  --lam-kl 0.18 --lam-stop 0.0 --ret-frac 0.22 --pin-layers all --eval-every 40
  --abort-check-step 60 --abort-min-loop-gain -1e9 --seed $SEED"
case $ARM in
  ctrl) EXTRA="--gate-lr-mult 12.0 --control-t1 --train-passes 2" ;;
  old)  EXTRA="--freeze-lora-steps 0 --gate-lr-mult 1.0 --anchor-dropout 0.0 --train-passes 2 --select-metric nll_t2" ;;
  ocB)  EXTRA="--gate-lr-mult 12.0 --delta-rms-match --freeze-lora-steps 60 --anchor-dropout 0.20 --train-passes 2 --select-metric nll_t2" ;;
  glm)  EXTRA="--gate-lr-mult 12.0 --glm-gate --damp-lr 5e-3 --damp-w-lr 1e-5 --train-passes 2 --select-metric nll_t2" ;;
esac
python3 -u /root/lq/q4/train_fp8_sft_q4.py $COMMON $EXTRA > /root/logs/train_${ARM}_s${SEED}.log 2>&1
echo "TRAIN EXIT $?" >> /root/logs/train_${ARM}_s${SEED}.log
