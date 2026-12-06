#!/bin/bash
# Measured decode throughput, after the logit sweep releases the GPU.
# Replaces the FLOP-proxy cost estimate, which is the wrong model for bandwidth-bound decoding.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "tools/mc_logit.py" >/dev/null; do sleep 120; done

# batch 1 = latency-bound single-stream decode, the regime where bandwidth dominates
# batch 16 = throughput regime, where weight reads amortise across sequences
for B in 1 16; do
  echo "=== A3B MoE (12 of 40 layers looped), batch $B"
  .venv/bin/python -u tools/decode_bench.py --model models/Qwen3.6-35B-A3B-8bit \
    --arms stock:-:1 loop:runs/v3_a3b_loop/s1b/ckpt_600.safetensors:2 \
           ctrl:runs/v3_a3b_ctrl/s1b/ckpt_600.safetensors:2 \
    --batch $B --tokens 192 --out runs/decode_bench_a3b_b$B.json
  echo "=== 9B dense (8 of 32 layers looped), batch $B"
  .venv/bin/python -u tools/decode_bench.py --model models/Qwen3.5-9B \
    --arms stock:-:1 loop:runs/v3_9b_loop/s1b/ckpt_600.safetensors:2 \
           ctrl:runs/v3_9b_ctrl/s1b/ckpt_600.safetensors:2 \
    --batch $B --tokens 192 --out runs/decode_bench_9b_b$B.json
done
echo "DECODE BENCH DONE"
