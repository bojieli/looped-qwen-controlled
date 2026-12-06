#!/bin/bash
# Stock-80B verified Direct rows via MLX on the 4-bit weights.
#
# vLLM was the plan (it gave 1,143 tok/s on the 27B) but the FP8 release is 77GB on an 80GB
# card, leaving 2GB — the engine OOMs before it can allocate a KV cache, and there is no
# smaller vLLM-loadable release here. MLX on the 4-bit copy is slower but fits, and this box
# already has those weights loaded and smoke-tested.
#
# --scale 0.6 keeps this off the critical path: ~2000 attempts -> ~1300 verified rows, the same
# order as the 9B's 1760 and the 27B's 2166. Both 80B arms train on identical data regardless,
# so the loop-vs-control contrast is unaffected by the pool size.
set -x
cd /root/loopedqwen-src
until [ -f /root/loopedqwen-src/env.sh ] && source /root/loopedqwen-src/env.sh && \
      ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
until [ -f models/Qwen3-Next-80B-A3B-Thinking-4bit/config.json ]; do sleep 60; done

ok=0
for try in 1 2 3; do
  if ./.venv/bin/python -u tools/gen_direct_mlx.py \
       --model models/Qwen3-Next-80B-A3B-Thinking-4bit \
       --out data_gen/qwen3next_80b --batch-size 32 --scale 0.6 \
       >> logs/gen_80b_mlx.log 2>&1; then ok=1; break; fi
  sleep 60
done
[ $ok -eq 1 ] || { echo "GENERATION FAILED" >> logs/prep_80b.log; exit 1; }
n=$(wc -l < data_gen/qwen3next_80b/sft.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 400 ] || { echo "TOO FEW ROWS: $n" >> logs/prep_80b.log; exit 1; }
./.venv/bin/python tools/prep_v3.py data_gen/qwen3next_80b data_gen/v3_80b >> logs/prep_80b.log 2>&1 \
  && echo "DATA READY ($n direct rows)" >> logs/prep_80b.log
