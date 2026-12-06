#!/bin/bash
# Qwen3-30B-A3B replication: generate the stock-model verified Direct rows the v3 recipe needs,
# then build the per-model SFT files.
#
# Why this model: a second MoE at ~3B active but a different design point -- 128 experts x 768
# wide and 48 layers, vs Qwen3.6-35B-A3B's 256 x 512 and 40 layers -- from a different
# pretraining run and generation, with native thinking mode. It tests whether the MoE result
# (recurrence significantly helps latent computation, p<0.0001 on MMLU-Pro answer-only) is a
# property of MoE models or a fluke of one checkpoint.
cd /home/ubuntu/loopedqwen-src
until grep -q "30B DONE" logs/dl_30b.log 2>/dev/null; do sleep 30; done

# vLLM needs the bf16 weights; the MLX 8-bit copy is for training/eval.
[ -d models/Qwen3-30B-A3B-bf16 ] || .venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3-30B-A3B', local_dir='models/Qwen3-30B-A3B-bf16',
                  allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model'])
print('BF16 DONE')" >> logs/dl_30b_bf16.log 2>&1

ok=0
for try in 1 2 3; do
  if python3 -u tools/gen_onpolicy.py --model models/Qwen3-30B-A3B-bf16 \
       --out data_gen/qwen3_30b --gpu-frac 0.85 --direct-max-tokens 1024 --direct-only \
       >> logs/gen_30b_vllm.log 2>&1; then ok=1; break; fi
  sleep 60
done
[ $ok -eq 1 ] || { echo "GENERATION FAILED" >> logs/prep_30b.log; exit 1; }
n=$(wc -l < data_gen/qwen3_30b/sft.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 500 ] || { echo "TOO FEW ROWS: $n" >> logs/prep_30b.log; exit 1; }
.venv/bin/python tools/prep_v3.py data_gen/qwen3_30b data_gen/v3_30b >> logs/prep_30b.log 2>&1 \
  && echo "DATA READY ($n direct rows)" >> logs/prep_30b.log
