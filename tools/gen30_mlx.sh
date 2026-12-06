#!/bin/bash
# Stock-Qwen3-30B-A3B verified Direct rows via MLX on the 8-bit weights.
#
# vLLM was the plan (1,143 tok/s on the dense 27B here) but its fused MoE kernels do not
# support this box's Blackwell sm_120: "No supported CUDA architectures found for major
# versions [12]". The 27B escaped that because it is dense. Both RTX PRO 6000 boxes are
# Blackwell, so MLX is the portable path.
#
# --scale 0.6 -> ~2000 attempts, the same order of verified rows as the 9B (1760) and 27B
# (2166). Both 30B arms train on identical data either way.
set -x
cd /root/loopedqwen-src
until [ -f /root/loopedqwen-src/env.sh ] && source /root/loopedqwen-src/env.sh && \
      ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
rm -rf /root/models/Qwen3-30B-A3B-bf16     # vLLM cannot use it on this GPU; reclaim ~60GB
ok=0
for try in 1 2 3; do
  if ./.venv/bin/python -u tools/gen_direct_mlx.py --model models/Qwen3-30B-A3B-8bit \
       --out data_gen/qwen3_30b --batch-size 32 --scale 0.6 \
       >> logs/gen_30b_mlx.log 2>&1; then ok=1; break; fi
  sleep 60
done
[ $ok -eq 1 ] || { echo "GENERATION FAILED" >> logs/prep_30b.log; exit 1; }
n=$(wc -l < data_gen/qwen3_30b/sft.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 400 ] || { echo "TOO FEW ROWS: $n" >> logs/prep_30b.log; exit 1; }
./.venv/bin/python tools/prep_v3.py data_gen/qwen3_30b data_gen/v3_30b >> logs/prep_30b.log 2>&1 \
  && echo "DATA READY ($n direct rows)" >> logs/prep_30b.log
