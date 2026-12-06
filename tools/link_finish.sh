#!/bin/bash
# Finish the partial link tests on Qwen3.6-35B: constant-vector replacement (seeds 0, 3; GSM8K) and
# link cut (seed 1 GSM8K; seed 3 MATH-500). Two streams, as in const_local.sh. Evals resume from their jsonl.
cd /home/ubuntu/loopedqwen-src
M=models/Qwen3.6-35B-A3B-8bit
ev() { # ev <run> <outdir-name> <bench> [const]
  local r=$1 o=runs/$1/$2 b=$3; local S=$o/${b}_think_T2.summary.json
  for try in 1 2 3; do
    [ -f "$S" ] && break
    LOOPQ_MPREV_CONST=$4 .venv/bin/python -u tools/eval_suite.py --model $M --checkpoint runs/$r/s1b/ckpt_600.safetensors \
      --passes 2 --benches $b:150:think --out $o --batch-size 12 \
      --think-max-tokens 16384 --think-budget 14336 >> logs/${2}_${r}_$b.log 2>&1
    sleep 20
  done
  [ -f "$S" ] && echo "OK $r $2 $b" || echo "FAILED $r $2 $b"
}
C=runs/v3_a3b_loop/mprev_const.safetensors
( ev v3_a3b_loop eval_const gsm8k_test $C; ev v3_a3b_loopnolink_s1 eval_budget gsm8k_test "" ) &
sleep 60
( ev v3_a3b_loop_s3 eval_const gsm8k_test $C; ev v3_a3b_loopnolink_s3 eval_budget math500 "" ) &
wait; echo "LINK FINISHED"
