#!/bin/bash
# Their published adapter on MMLU-Pro, here on the fast local card, while the A100 finishes
# MATH-500 for the same adapter. Splitting the two benchmarks across boxes completes the 27B
# four-way table sooner without duplicating work; both write to their own output dirs and are
# merged for analysis.
cd /home/ubuntu/loopedqwen-src
for try in 1 2 3; do
  .venv/bin/python -u tools/eval_suite.py --model models/Qwen3.8-27B-8bit \
    --checkpoint models/Looped-Qwen3.8-27B-adapter/ckpt_final.safetensors --passes 2 \
    --benches mmlupro:150:think --out runs/e27/theirs --batch-size 12 \
    --think-max-tokens 16384 >> logs/e27_theirs_mmlu_local.log 2>&1 && break
  sleep 60
done
# only claim success if the per-item rows actually exist: an unconditional marker here is
# how a failed run once looked complete (see tools/pull_runs.sh for the related incident)
n=$(wc -l < runs/e27/theirs/mmlupro_think_T2.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 150 ] && echo "THEIRS MMLUPRO DONE ($n rows)" >> logs/e27_theirs_mmlu_local.log \
                || echo "THEIRS MMLUPRO INCOMPLETE ($n rows)" >> logs/e27_theirs_mmlu_local.log
