#!/bin/bash
# usage: moe80b.sh <loop|ctrl>
#
# Qwen3-Next-80B-A3B-Thinking, the third MoE and the sparsest: 10 of 512 experts per token
# (1.95%), vs Qwen3.6-35B-A3B's 8/256 (3.1%) and Qwen3-30B-A3B's 8/128 (6.3%). Same
# `qwen3_next` architecture as the A3B, so no code work.
#
# Two deviations, both forced and both harmless to the loop-vs-control contrast:
#
#  1. 4-bit weights. 8-bit is 80GB of weights alone. Both arms share the identical quantized
#     base, so the contrast is unaffected; only cross-model absolute numbers are.
#  2. Public-reconstruction training data only (data_gen/v3_80b), with no model-specific
#     rejection-sampled Direct rows. This model's chat template has no `enable_thinking` flag --
#     it is thinking-only -- so generated "direct" rows come back as truncated thinking traces
#     (62% keep rate vs 96% on the 30B). Both arms get byte-identical data regardless.
#
# Evaluation is logit-scored MMLU-Pro only (tools/mc_logit.py), which never generates: it reads
# the logprob over option letters as a forced choice. That is what makes a thinking-only model
# testable on the answer-only axis at all, and it removes the sampling, truncation and
# regex-grading noise that the generation path carried.
set -x
ARM=$1
cd /root/loopedqwen-src
until [ -f /root/loopedqwen-src/env.sh ] && source /root/loopedqwen-src/env.sh && \
      ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done

M=models/Qwen3-Next-80B-A3B-Thinking-4bit
[ -f $M/config.json ] || ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen3-Next-80B-A3B-Thinking-4bit', local_dir='$M')
print('80B DONE')" > logs/dl_80b.log 2>&1

until [ -s data_gen/v3_80b/sft_train_4k_curated.jsonl ]; do sleep 60; done
tools/v3_stage.sh 80b $ARM 62 > logs/stage_80b_$ARM.out 2>&1

CK=runs/v3_80b_${ARM}/s1b/ckpt_600.safetensors
[ -f "$CK" ] || { echo "80B $ARM TRAINING FAILED" >&2; exit 1; }
for try in 1 2 3; do
  ./.venv/bin/python -u tools/mc_logit.py --model $M --checkpoint "$CK" --passes 2 \
    --n 500 --out runs/logit/80b_${ARM}.json --memory-limit-gb 70 \
    >> logs/logit_80b_${ARM}.log 2>&1 && break
  sleep 60
done
# stock baseline too, once, from the loop box
if [ "$ARM" = loop ] && [ ! -f runs/logit/80b_stock.json ]; then
  ./.venv/bin/python -u tools/mc_logit.py --model $M --passes 1 --n 500 \
    --out runs/logit/80b_stock.json --memory-limit-gb 70 >> logs/logit_80b_stock.log 2>&1
fi
echo "80B $ARM DONE" >> logs/logit_80b_${ARM}.log
