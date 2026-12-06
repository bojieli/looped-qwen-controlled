#!/bin/bash
# usage: q4_serve.sh <stock|d1|T2|T3> [ckpt]
ARM=$1; CK=${2:-/root/q4loop/ckpt_best.safetensors}
COMMON=(--trust-remote-code --dtype bfloat16 --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"fp8"}'
  --engram-config '{"cpu_offload": true}' --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
  --max-model-len 20480 --max-num-seqs 48 --gpu-memory-utilization 0.92 --tokenizer-mode qwen4 --reasoning-parser qwen4 --port 8000 --seed 0)
case $ARM in
  stock) ;;
  d1) export VLLM_LOOPED_CKPT=$CK VLLM_LOOPED_CONTROL_T1=1 VLLM_LOOPED_NUM_PASSES=1 VLLM_LOOPED_CD_OMEGA=0.0
      COMMON+=(--hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}');;
  T2|T3) export VLLM_LOOPED_CKPT=$CK VLLM_LOOPED_NUM_PASSES=${ARM#T} VLLM_LOOPED_CD_OMEGA=0.0 VLLM_LOOPED_CD_REF=first
      COMMON+=(--hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}');;
esac
exec vllm serve Qwen/Qwen4-35B-A3B-FP8 "${COMMON[@]}" > /root/logs/serve_$ARM.log 2>&1
