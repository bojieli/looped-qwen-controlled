#!/bin/bash
# Thinking-mode evals on Qwen3-Next-80B-A3B-Thinking (third MoE, sparsest: 10/512 experts).
# The 80B was excluded from the ANSWER-ONLY comparison because its template is thinking-only
# (stock scores below chance on a forced first-token answer). Thinking mode is its native mode,
# so the thinking-token comparison -- the claim that matters -- is valid here and was never run.
# Caveat carried from training: public-reconstruction data only, 4-bit weights; both arms and
# stock share the same base, so loop-vs-ctrl is unaffected.
cd /home/ubuntu/loopedqwen-src
until grep -q "THINK SEEDS FINISHED" logs/think_seeds.out; do sleep 60; done
until grep -q "80B DONE" logs/dl_80b_local.log; do sleep 60; done
M=models/Qwen3-Next-80B-A3B-Thinking-4bit; B=gsm8k_test:150:think,math500:150:think
run() { local name=$1; shift
  ls runs/v3_80b_$name/eval/math500_think_T*.summary.json >/dev/null 2>&1 && return
  for try in 1 2; do
    .venv/bin/python -u tools/eval_suite.py --model $M "$@" --benches $B --out runs/v3_80b_$name/eval \
      --batch-size 8 --think-max-tokens 16384 >> logs/think_80b_$name.log 2>&1 && break
    sleep 60
  done
  echo "80B $name: $(ls runs/v3_80b_$name/eval/*think*.summary.json 2>/dev/null | wc -l)/2 summaries"
}
# Stock only. The first-run adapters (runs/v3_80b_*) were trained with Direct rows and are not
# evaluated: they learned an instruct mode this model does not have. The thinking-only retrain
# (runs/v3_80bt_*, tools/moe80t.sh) is evaluated on its own rented boxes.
run stock --passes 1
echo "THINK80 FINISHED"
