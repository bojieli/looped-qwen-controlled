#!/bin/bash
# usage: run_one.sh <w1|w2|w3> <repeat k> "<TAG|CKPT|OMEGA;...>"
# One worker process of upstream's harness (patched copy: seed base, raw text, no HF sync).
W=$1; K=$2; ARMS=$3
CK=/root/q4loop/ckpt_best_alesha_v3.safetensors
ARMS=${ARMS//CKPT/$CK}
cd /workspace/loopedqwen
export PYTHONPATH=/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen
export RECHECK_SEED_BASE=$((42 + 1000 * K))
export RECHECK_THINK_BUDGET=${RECHECK_THINK_BUDGET:-24576}
export VLLM_CACHE_ROOT=/tmp/vllm_eval_cache_$W
unset VLLM_EVAL_HF_SYNC_REPO HF_TOKEN HUGGING_FACE_HUB_TOKEN
case $W in
  w1) F="--control-t1 --num-passes 1";;
  w2) F="--num-passes 2 --cd-ref first";;
  w3) F="--num-passes 3 --cd-ref first";;
esac
cd /tmp
python3 -u /workspace/loopedqwen/scripts/vllm_eval_recheck_budget.py --worker --model Qwen/Qwen4-35B-A3B-FP8 \
  --out-dir /root/recheck_budget/r$K --think-cap 28672 \
  --only-suites livecodebench_v6,aime_2024,aime_2025 $F --arms "$ARMS" >> /root/logs/runb_${W}_r$K.log 2>&1
echo "BRUN $W r$K EXIT $?" >> /root/logs/queue.log
