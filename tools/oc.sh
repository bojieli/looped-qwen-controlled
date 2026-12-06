#!/bin/bash
# usage: oc.sh <a3b|30b> [seed]      (rented box, /root)
# Upstream v4 "open channel" Phase A on our models: ONLY the cross-pass bridges train (workspace
# entry + mixers, RMS-matched deltas, fast g_state LR); every LoRA stays exactly zero (--lora-lr 0).
# So T=1 is the stock model bit-for-bit and anything T>=2 does differently is the loop's doing --
# there is no "was it the data?" confound to control for. This is the configuration upstream's
# released Looped-Qwen4-35B-A3B uses (0 LoRAs, bridges only).
# Evaluated at T=2 and T=3 against stock (T=1), thinking mode, thinking budget on every arm.
set -x
M=$1; SEED=${2:-0}
cd /root/loopedqwen-src
until [ -f env.sh ] && source env.sh && ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done
if [ $M = a3b ]; then DIR=models/Qwen3.6-35B-A3B-8bit; B="--core-start 16 --core-end 28"; CODA=8; BENCH="gsm8k_test math500 mmlupro"
else DIR=models/Qwen3-30B-A3B-8bit; B="--core-start 16 --core-end 32"; CODA=12; BENCH="gsm8k_test math500"; fi
until [ -f /root/MODEL_PUSHED ]; do sleep 30; done
SFX=""; SEEDARG=""; [ "$SEED" != 0 ] && { SFX="_s$SEED"; SEEDARG="--seed $SEED"; }
T=${M}_oc$SFX; O=runs/v4_$T; CK=$O/pa/ckpt_150.safetensors
if [ ! -f "$CK" ]; then
  ( cd loopedqwen && for try in 1 2; do ../.venv/bin/python -u train_loop.py --model ../$DIR $B $SEEDARG \
      --delta-rms-match --gate-lr 2.5e-3 --lr 2.5e-4 --lora-lr 0.0 --max-train-passes 4 --lora-rank 16 \
      --coda-lora-layers $CODA --code-data ../data_gen/v3_$M/sft_train_4k_curated.jsonl \
      --ext-coding-frac 0.90 --drop-truncated --respect-item-thinking --kl-on-all --lam-stop 0.0 \
      --match-effort-to-len --t2-prob 0.65 --n-coding 120 --n-per-latent-task 120 --steps 150 \
      --grad-accum 2 --seq-len 2560 --delta-chunk-size 128 --lam-kl 0.18 --lam-mtp 0 --lam-dflash 0 \
      --thinking-mix 0.80 --ret-frac 0.20 --ckpt-every 50 --memory-limit-gb 70 --auto-resume \
      --out ../$O/pa >> ../logs/v4_${T}_pa.log 2>&1 && break; sleep 30; done )
fi
[ -f "$CK" ] || { echo "TRAIN FAILED $T"; echo "OC $T FINISHED"; exit 1; }
ev() { # ev <outdir> <bench> <passes> [ckpt args]
  local o=$1 b=$2 P=$3; shift 3
  for try in 1 2 3; do
    [ -f $o/${b}_think_T$P.summary.json ] && break
    ./.venv/bin/python -u tools/eval_suite.py --model $DIR "$@" --passes $P \
      --benches "$b:150:think" --out $o --batch-size 12 --think-max-tokens 16384 \
      --think-budget 14336 >> logs/think_$(basename $(dirname $o))_${b}_T$P.log 2>&1
    sleep 20
  done; }
for b in $BENCH; do ev $O/eval_budget $b 2 --checkpoint $CK; done
for b in $BENCH; do ev $O/eval_budget $b 3 --checkpoint $CK; done
if [ "$SEED" = 0 ]; then for b in $BENCH; do ev runs/${M}_stock/eval_budget $b 1; done; fi
echo "ARM $T finished: $(ls $O/eval_budget/*.summary.json 2>/dev/null | wc -l) summaries"
echo "OC $T FINISHED"
