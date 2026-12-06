#!/bin/bash
# 30B recurrent arm evaluation, on the box that trained it, so it starts the moment training
# ends rather than queueing behind the local box's stock/control runs.
#
# Same ordering rationale as tools/ev30.sh: answer-only and non-thinking modes first, because
# that is where the A3B MoE finding lives (+7.4 / +5.4 / +4.3, all significant) and where
# thinking mode was a tie. Thinking mode last.
cd /root/loopedqwen-src
source /root/loopedqwen-src/env.sh
until [ -f runs/v3_30b_loop/s1b/ckpt_600.safetensors ]; do sleep 60; done
M=models/Qwen3-30B-A3B-8bit
CK=runs/v3_30b_loop/s1b/ckpt_600.safetensors
BARE="gsm8k_test:500:bare,math500:500:bare,mmlupro:500:bare"
DIR="math500:200:direct,humaneval:164:direct,lc_test:150:direct,mmlupro:200:direct"

run() { local log=$1; shift
  for try in 1 2 3; do
    ./.venv/bin/python -u tools/eval_suite.py "$@" >> "$log" 2>&1 && return 0
    sleep 60
  done
  echo "FAILED: $*" >> "$log"
}
run logs/ev30_loop_rest.log --model $M --checkpoint $CK --passes 2 --benches "$BARE,$DIR" \
    --out runs/v3_30b_loop/eval --batch-size 12 --direct-max-tokens 2048
run logs/ev30_loop_think.log --model $M --checkpoint $CK --passes 2 \
    --benches gsm8k_test:150:think,math500:150:think \
    --out runs/v3_30b_loop/eval --batch-size 8 --think-max-tokens 16384
n=$(wc -l < runs/v3_30b_loop/eval/mmlupro_bare_T2.jsonl 2>/dev/null || echo 0)
[ "$n" -ge 500 ] && echo "30B LOOP EVAL DONE" >> logs/ev30_loop_think.log \
                 || echo "30B LOOP EVAL INCOMPLETE ($n)" >> logs/ev30_loop_think.log
