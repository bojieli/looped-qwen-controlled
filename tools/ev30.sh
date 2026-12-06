#!/bin/bash
# Qwen3-30B-A3B evaluation: the second MoE, replicating the Qwen3.6-35B-A3B result.
#
# Order matters. The answer-only probe and non-thinking modes come FIRST, because that is where
# the MoE finding lives (A3B: MMLU-Pro answer-only +7.4 p<0.0001, MATH-500 answer-only +5.4
# p=0.005, HumanEval+ +4.3 p=0.016) and where thinking mode was a tie (p=1.0 twice). If the
# replication only gets partway, the informative half is already done.
#
# Also finishes the paused their-adapter MMLU-Pro run (96/150 rows on disk) first since it is
# nearly complete and the card is free.
cd /home/ubuntu/loopedqwen-src
M=models/Qwen3-30B-A3B-8bit
BARE="gsm8k_test:500:bare,math500:500:bare,mmlupro:500:bare"
DIR="math500:200:direct,humaneval:164:direct,lc_test:150:direct,mmlupro:200:direct"
THINK="gsm8k_test:150:think,math500:150:think"

run() { local log=$1; shift
  for try in 1 2 3; do
    .venv/bin/python -u tools/eval_suite.py "$@" >> "$log" 2>&1 && return 0
    sleep 60
  done
  echo "FAILED: $*" >> "$log"
}

# finish the interrupted 27B job first (resumes from its 96 existing rows)
run logs/e27_theirs_mmlu_local.log --model models/Qwen3.8-27B-8bit \
    --checkpoint models/Looped-Qwen3.8-27B-adapter/ckpt_final.safetensors --passes 2 \
    --benches mmlupro:150:think --out runs/e27/theirs --batch-size 12 --think-max-tokens 16384

# 30B: stock baseline, then the control arm; the recurrent arm is added when it finishes training
for spec in "stock|--passes 1|" "ctrl|--passes 2|--checkpoint runs/v3_30b_ctrl/s1b/ckpt_600.safetensors"; do
  arm=${spec%%|*}; rest=${spec#*|}; passes=${rest%%|*}; ck=${rest#*|}
  run logs/ev30_${arm}_rest.log --model $M $passes $ck --benches "$BARE,$DIR" \
      --out runs/v3_30b_${arm}/eval --batch-size 12 --direct-max-tokens 2048
  run logs/ev30_${arm}_think.log --model $M $passes $ck --benches "$THINK" \
      --out runs/v3_30b_${arm}/eval --batch-size 8 --think-max-tokens 16384
done
echo "30B STOCK+CTRL EVAL DONE" >> logs/ev30_ctrl_think.log
