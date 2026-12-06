#!/bin/bash
# usage (on the box): recheck_arm.sh <tag> <stock|ctrl|loop|glm> [ckpt]
# Upstream's LiveCodeBench v6 (60) + AIME 2024/2025 harness, in the sibling recheck fork's patched copy
# (tools/q4/recheck/vllm_eval_recheck.py: fixed seed base, raw text kept, HF sync disabled). One repeat, omega 0.
TAG=$1; KIND=$2; CK=${3:-none}
for p in $(pgrep -f "[v]llm serve"); do kill $p; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 3; done
cp /root/lq/q4/recheck/vllm_eval_recheck.py /workspace/loopedqwen/scripts/vllm_eval_recheck.py
export PYTHONPATH=/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen
# the harness imports the plugin from the source tree: put the patched model file there too (identical unless VLLM_LOOPED_GLM=1)
S=/workspace/loopedqwen/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py
[ -f $S.orig ] || cp $S $S.orig; cp /root/lq/q4/modeling_looped_qwen4_exp_q4.py $S
export RECHECK_SEED_BASE=42 VLLM_CACHE_ROOT=/tmp/vllm_eval_cache_$KIND
unset VLLM_EVAL_HF_SYNC_REPO HF_TOKEN HUGGING_FACE_HUB_TOKEN VLLM_LOOPED_GLM
case $KIND in
  stock) F="--control-t1 --num-passes 1"; ARMS="$TAG|none|0.0" ;;
  ctrl)  F="--control-t1 --num-passes 1"; ARMS="$TAG|$CK|0.0" ;;
  loop)  F="--num-passes 2 --cd-ref first"; ARMS="$TAG|$CK|0.0" ;;
  glm)   F="--num-passes 2 --cd-ref first"; ARMS="$TAG|$CK|0.0"; export VLLM_LOOPED_GLM=1 PYTHONPATH=/workspace/loopedqwen ;;  # installed (patched) plugin, not the source tree
esac
cd /tmp
python3 -u /workspace/loopedqwen/scripts/vllm_eval_recheck.py --worker --model Qwen/Qwen4-35B-A3B-FP8 \
  --out-dir /root/recheck/r0 --think-cap 28672 --only-suites livecodebench_v6,aime_2024,aime_2025 $F --arms "$ARMS" \
  > /root/logs/recheck_$TAG.log 2>&1
echo "RECHECK $TAG EXIT $?" | tee -a /root/logs/recheck_$TAG.log
