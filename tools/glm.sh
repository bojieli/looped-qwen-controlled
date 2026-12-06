#!/bin/bash
# usage: glm.sh <a3b|30b> [seed]      (rented box, /root)
# GLM-5.4-style loop arm (v3_stage.sh arm "glm"): train, then thinking evals with the thinking
# budget, one at a time. Compared against the existing ctrl / loop arms of the same seed.
set -x
M=$1; SEED=${2:-0}
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
if [ $M = a3b ]; then DIR=models/Qwen3.6-35B-A3B-8bit; REPO=mlx-community/Qwen3.6-35B-A3B-8bit; BENCH="gsm8k_test math500 mmlupro"
else DIR=models/Qwen3-30B-A3B-8bit; REPO=mlx-community/Qwen3-30B-A3B-8bit; BENCH="gsm8k_test math500"; fi
until [ -f /root/MODEL_PUSHED ]; do sleep 30; done
SFX=""; [ "$SEED" != 0 ] && SFX="_s$SEED"
T=${M}_glm$SFX; CK=runs/v3_$T/s1b/ckpt_600.safetensors
[ -f "$CK" ] || tools/v3_stage.sh $M glm 70 $SEED > logs/stage_$T.out 2>&1
[ -f "$CK" ] || { echo "TRAIN FAILED $T"; echo "GLM $T FINISHED"; exit 1; }
for b in $BENCH; do
  for try in 1 2 3; do
    [ -f runs/v3_$T/eval_budget/${b}_think_T2.summary.json ] && break
    ./.venv/bin/python -u tools/eval_suite.py --model $DIR --checkpoint $CK --passes 2 \
      --benches "$b:150:think" --out runs/v3_$T/eval_budget --batch-size 12 --think-max-tokens 16384 \
      --think-budget 14336 >> logs/think_v3_${T}_$b.log 2>&1
    sleep 20
  done
done
echo "ARM $T finished: $(ls runs/v3_$T/eval_budget/*_think_T2.summary.json 2>/dev/null | wc -l) think summaries"
echo "GLM $T FINISHED"
