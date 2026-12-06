#!/bin/bash
# usage: seed2.sh <loop|ctrl>
# A3B replication at a different training seed. The headline MoE finding (recurrence gains
# +7.4 on MMLU-Pro answer-only, p<0.0001) rests on ONE model AND ONE training seed. A second
# seed is the cheaper and more dangerous confound to rule out: if that gap came from a lucky
# LoRA init or data order, this exposes it. Model and data already exist, so only training
# time is spent.
#
# Chosen over the Qwen3-Next-80B run originally planned here: that model is Thinking-only (no
# enable_thinking in its chat template), so it cannot run the non-thinking or answer-only modes
# where the finding actually lives.
set -x
ARM=$1
cd /root/loopedqwen-src
until [ -f /root/loopedqwen-src/env.sh ] && source /root/loopedqwen-src/env.sh && \
      ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
[ -f models/Qwen3.6-35B-A3B-8bit/config.json ] || ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen3.6-35B-A3B-8bit', local_dir='models/Qwen3.6-35B-A3B-8bit')
print('A3B DONE')" > logs/dl_a3b.log 2>&1
until [ -s data_gen/v3_a3b/sft_train_4k_curated.jsonl ]; do sleep 60; done
tools/v3_stage.sh a3b $ARM 62 1 > logs/stage_a3b_${ARM}_s1.out 2>&1
