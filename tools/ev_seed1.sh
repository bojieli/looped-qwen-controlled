#!/bin/bash
# usage: ev_seed1.sh <loop|ctrl>
# A3B seed-1 evaluation. This is now the decisive run of the project.
#
# The one positive finding (Qwen3.6-35B-A3B: recurrence +7.4 over its control on MMLU-Pro
# answer-only, p<0.0001) failed to replicate on a second MoE (Qwen3-30B-A3B: loop lands on
# stock, 21/24, p=0.766). The remaining explanation is that the A3B result was a fluke of one
# training run -- which this seed-1 pair tests directly on the same model and the same data.
#
# Only the answer-only probe and non-thinking modes are run, in that order: the finding lives
# entirely in those modes (thinking mode was a tie, p=1.0 twice), so thinking adds cost without
# bearing on the question.
cd /root/loopedqwen-src
source /root/loopedqwen-src/env.sh
ARM=$1
CK=runs/v3_a3b_${ARM}_s1/s1b/ckpt_600.safetensors
until [ -f "$CK" ]; do sleep 60; done
M=models/Qwen3.6-35B-A3B-8bit
BARE="mmlupro:500:bare,math500:500:bare,gsm8k_test:500:bare"
DIR="humaneval:164:direct,math500:200:direct,mmlupro:200:direct,lc_test:150:direct"

run() { local log=$1; shift
  for try in 1 2 3; do
    ./.venv/bin/python -u tools/eval_suite.py "$@" >> "$log" 2>&1 && return 0
    sleep 60
  done
  echo "FAILED: $*" >> "$log"
}
run logs/ev_a3b_${ARM}_s1.log --model $M --checkpoint "$CK" --passes 2 \
    --benches "$BARE,$DIR" --out runs/v3_a3b_${ARM}_s1/eval --batch-size 12 --direct-max-tokens 2048
n=$(wc -l < runs/v3_a3b_${ARM}_s1/eval/mmlupro_bare_T2.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 500 ] && echo "SEED1 $ARM EVAL DONE ($n rows)" >> logs/ev_a3b_${ARM}_s1.log \
                 || echo "SEED1 $ARM EVAL INCOMPLETE ($n rows)" >> logs/ev_a3b_${ARM}_s1.log
