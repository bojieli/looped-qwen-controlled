#!/bin/bash
# usage: seed3.sh <loop|ctrl>
# Third A3B training seed. Two seeds gave +7.4 and +2.6 on the surviving benchmark (MMLU-Pro
# answer-only) and a sign flip on MATH-500 answer-only, where the CONTROL moved 15 points
# between runs. Two points cannot separate "real effect with noisy magnitude" from "noise
# around zero"; a third makes the spread estimable.
set -x
ARM=$1
cd /root/loopedqwen-src
until [ -f /root/loopedqwen-src/env.sh ] && source /root/loopedqwen-src/env.sh && \
      ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
until [ -s data_gen/v3_a3b/sft_train_4k_curated.jsonl ]; do sleep 60; done
tools/v3_stage.sh a3b $ARM 62 2 > logs/stage_a3b_${ARM}_s2.out 2>&1
# evaluate immediately: only the two answer-only benchmarks that carry the finding
CK=runs/v3_a3b_${ARM}_s2/s1b/ckpt_600.safetensors
[ -f "$CK" ] || exit 1
for try in 1 2 3; do
  ./.venv/bin/python -u tools/eval_suite.py --model models/Qwen3.6-35B-A3B-8bit \
    --checkpoint "$CK" --passes 2 --benches mmlupro:500:bare,math500:500:bare \
    --out runs/v3_a3b_${ARM}_s2/eval --batch-size 12 >> logs/ev_a3b_${ARM}_s2.log 2>&1 && break
  sleep 60
done
echo "SEED2 $ARM DONE" >> logs/ev_a3b_${ARM}_s2.log
