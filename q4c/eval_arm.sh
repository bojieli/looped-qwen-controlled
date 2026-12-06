#!/bin/bash
# usage (on the box): eval_arm.sh <tag> <stock|ctrl|loop|glm> [ckpt]
# Budgeted evaluation, identical for every arm: LiveCodeBench v6 (60) + AIME 2024/2025 x3 repeats (upstream prompts, items,
# graders, xhigh, temp 0.6; thinking budget 24,576 of 28,672, forced close) and our 150-item MATH-500 once (xhigh, greedy,
# budget 14,336 of 16,384). Rows: /root/q4c_eval/r<k>/<suite>_<tag>.jsonl
TAG=$1; KIND=$2; CK=${3:-none}
for p in $(pgrep -f "[v]llm serve"); do kill $p; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 3; done
cp /root/lq/q4/vllm_eval_q4c.py /workspace/loopedqwen/scripts/vllm_eval_q4c.py
S=/workspace/loopedqwen/vllm_looped_qwen38/vllm_looped_qwen38/modeling_looped_qwen4_exp.py
[ -f $S.orig ] || cp $S $S.orig; cp /root/lq/q4/modeling_looped_qwen4_exp_q4.py $S
unset VLLM_EVAL_HF_SYNC_REPO HF_TOKEN HUGGING_FACE_HUB_TOKEN VLLM_LOOPED_GLM Q4C_EFFORT
export PYTHONPATH=/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen
export RECHECK_THINK_BUDGET=24576 VLLM_CACHE_ROOT=/tmp/vllm_eval_cache_$KIND
case $KIND in
  stocklow) F="--control-t1 --num-passes 1"; ARMS="$TAG|none|0.0"; export Q4C_EFFORT=low ;;
  stock) F="--control-t1 --num-passes 1"; ARMS="$TAG|none|0.0" ;;
  ctrl)  F="--control-t1 --num-passes 1"; ARMS="$TAG|$CK|0.0" ;;
  loop)  F="--num-passes 2 --cd-ref first"; ARMS="$TAG|$CK|0.0" ;;
  glm)   F="--num-passes 2 --cd-ref first"; ARMS="$TAG|$CK|0.0"; export VLLM_LOOPED_GLM=1 PYTHONPATH=/workspace/loopedqwen ;;
esac
cd /tmp
for K in 0 1 2; do
  export RECHECK_SEED_BASE=$((42 + 1000 * K))
  SUITES=livecodebench_v6,aime_2024,aime_2025; [ $K = 0 ] && SUITES=math500,aime_2024,aime_2025,livecodebench_v6
  for try in 1 2; do
    python3 -u /workspace/loopedqwen/scripts/vllm_eval_q4c.py --worker --model Qwen/Qwen4-35B-A3B-FP8 \
      --out-dir /root/q4c_eval/r$K --think-cap 28672 --only-suites $SUITES $F --arms "$ARMS" >> /root/logs/eval_${TAG}_r$K.log 2>&1 && break
    sleep 20
  done
done
echo "EVAL $TAG FINISHED" >> /root/logs/pipeline.log
