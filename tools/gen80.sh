#!/bin/bash
# Stock-Qwen3-Next-80B verified Direct rows for the v3 recipe, via vLLM on bf16 weights.
# Runs on this box while the paired box downloads the 4-bit training weights.
#
# 80B bf16 is ~160GB, which does not fit alongside anything else, so this uses the FP8 release
# (~80GB) if vLLM can load it, else falls back to generating from the 4-bit MLX copy (slower).
set -x
cd /root/loopedqwen-src
# env.sh is written by provision.sh, which may still be running: re-source each attempt
until [ -f /root/loopedqwen-src/env.sh ] && source /root/loopedqwen-src/env.sh && \
      ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done

[ -d /root/.vllmenv ] || {
  python3 -m venv /root/.vllmenv
  /root/.vllmenv/bin/pip install -q --upgrade pip setuptools wheel
  /root/.vllmenv/bin/pip install -q vllm pyarrow
}

MODEL=/root/models/Qwen3-Next-80B-A3B-Thinking-FP8
[ -f $MODEL/config.json ] || ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-Next-80B-A3B-Thinking-FP8', local_dir='$MODEL',
                  allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'])
print('80B FP8 DONE')" > logs/dl_80b_fp8.log 2>&1

ok=0
for try in 1 2 3; do
  if /root/.vllmenv/bin/python -u tools/gen_onpolicy.py --model $MODEL \
       --out data_gen/qwen3next_80b --gpu-frac 0.90 --direct-max-tokens 1024 --direct-only \
       >> logs/gen_80b_vllm.log 2>&1; then ok=1; break; fi
  sleep 60
done
[ $ok -eq 1 ] || { echo "GENERATION FAILED" >> logs/prep_80b.log; exit 1; }
n=$(wc -l < data_gen/qwen3next_80b/sft.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 500 ] || { echo "TOO FEW ROWS: $n" >> logs/prep_80b.log; exit 1; }
./.venv/bin/python tools/prep_v3.py data_gen/qwen3next_80b data_gen/v3_80b >> logs/prep_80b.log 2>&1 \
  && echo "DATA READY ($n direct rows)" >> logs/prep_80b.log
rm -rf $MODEL   # free the generation weights; the 4-bit copy is what trains
