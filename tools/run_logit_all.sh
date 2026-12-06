#!/bin/bash
# Deterministic logit-scored MMLU-Pro across every arm in the study.
#
# The MoE finding rests on MMLU-Pro answer-only, which was measured by generating <=48 tokens
# and grading the text -- stacking sampling, truncation and lenient-regex noise on one number.
# This re-measures it with no generation at all (tools/mc_logit.py). If the effect survives, it
# is real; if it dissolves, it was a grading artifact.
cd /home/ubuntu/loopedqwen-src
run() { # run <label> <model> <ckpt-or-"-"> <passes>
  local label=$1 m=$2 ck=$3 p=$4 out="runs/logit/${1}.json"
  [ -f "$out" ] && { echo "skip $label (done)"; return; }
  mkdir -p runs/logit
  local args=(--model "$m" --passes "$p" --n 500 --out "$out" --memory-limit-gb 60)
  [ "$ck" != "-" ] && args+=(--checkpoint "$ck")
  echo "== $label"
  for try in 1 2; do
    .venv/bin/python -u tools/mc_logit.py "${args[@]}" >> logs/logit_${label}.log 2>&1 && return
    sleep 30
  done
  echo "FAILED $label"
}

A3B=models/Qwen3.6-35B-A3B-8bit
B30=models/Qwen3-30B-A3B-8bit
B9=models/Qwen3.5-9B
B27=models/Qwen3.8-27B-8bit

# MoE arms first: this is where the finding lives
run a3b_stock     $A3B -                                            1
run a3b_loop      $A3B runs/v3_a3b_loop/s1b/ckpt_600.safetensors     2
run a3b_ctrl      $A3B runs/v3_a3b_ctrl/s1b/ckpt_600.safetensors     2
run a3b_loop_s1   $A3B runs/v3_a3b_loop_s1/s1b/ckpt_600.safetensors  2
run a3b_ctrl_s1   $A3B runs/v3_a3b_ctrl_s1/s1b/ckpt_600.safetensors  2
run 30b_stock     $B30 -                                            1
run 30b_loop      $B30 runs/v3_30b_loop/s1b/ckpt_600.safetensors     2
run 30b_ctrl      $B30 runs/v3_30b_ctrl/s1b/ckpt_600.safetensors     2
# dense arms, for the architecture contrast
run 9b_stock      $B9  -                                            1
run 9b_loop       $B9  runs/v3_9b_loop/s1b/ckpt_600.safetensors      2
run 9b_ctrl       $B9  runs/v3_9b_ctrl/s1b/ckpt_600.safetensors      2
run 27b_stock     $B27 -                                            1
run 27b_loop      $B27 runs/v3_27b_loop/s1b/ckpt_600.safetensors     2
run 27b_ctrl      $B27 runs/v3_27b_ctrl/s1b/ckpt_600.safetensors     2
run 27b_theirs    $B27 models/Looped-Qwen3.8-27B-adapter/ckpt_final.safetensors 2
echo "LOGIT SWEEP DONE"
