#!/bin/bash
# usage (on the box): serve.sh <stock|oc|glm|ctrl> [ckpt] [passes]
# Flags are the model card's serve command; stock runs the unmodified architecture with the same flags.
ARM=$1; CK=$2; T=${3:-2}
for p in $(pgrep -f "[v]llm serve"); do kill $p; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 3; done
ARGS=(--trust-remote-code --dtype bfloat16 --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype": "fp8"}'
      --engram-config '{"cpu_offload": true}' --compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
      --max-model-len 20480 --served-model-name q4 --port 8000 --reasoning-parser qwen4 --tokenizer-mode qwen4)
case $ARM in
  stock) ;;
  ctrl)  export VLLM_LOOPED_CKPT=$CK VLLM_LOOPED_CONTROL_T1=1
         ARGS+=(--hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}') ;;
  glm)   export VLLM_LOOPED_CKPT=$CK VLLM_LOOPED_NUM_PASSES=$T VLLM_LOOPED_GLM=1 VLLM_LOOPED_CD_OMEGA=0
         export VLLM_CACHE_ROOT=/root/.cache/vllm_glm
         ARGS+=(--hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}') ;;
  oc)    export VLLM_LOOPED_CKPT=$CK VLLM_LOOPED_NUM_PASSES=$T VLLM_LOOPED_CD_OMEGA=0
         ARGS+=(--hf-overrides '{"architectures":["LoopedQwen4MoeForCausalLM"]}') ;;
esac
exec vllm serve /root/model "${ARGS[@]}" > /root/logs/serve_${ARM}.log 2>&1
