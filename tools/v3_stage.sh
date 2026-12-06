#!/bin/bash
# usage: v3_stage.sh <9b|a3b|27b|30b|80b|80bt|gptoss> <loop|ctrl> [memory-limit-gb] [seed]
#
# 30b = Qwen3-30B-A3B, the MoE replication: 48 layers, 128 experts x 768 wide (vs a3b's 40
# layers, 256 x 512), same ~3B active. Core 16-32 is 16 of 48 layers = 33%, matching a3b's
# 12 of 40 = 30%. Needs the architecture shims in looped_qwen38.py (qwen3_moe has no
# shared_expert and no is_linear).
#
# 27b uses the published adapter's own geometry, read out of
# models/Looped-Qwen3.8-27B-adapter/ckpt_final.json: core_start 24, core_end 40,
# lora_rank 16, coda_lora_layers 12, mixer/entry rank 128. That makes our 27B recurrent arm
# directly comparable to theirs, so their adapter calibrates our data reconstruction.
#
#   loop  recurrent depth: workspace-gated state + cross-pass mixer (the article's design)
#   ctrl  --mode anchor_reset --no-mixer --force-passes 2
#   glm   --mode glm_gate --force-passes 2 (GLM-5.4-style damp gates; see DampGate)
#
# What ctrl actually is: with anchor_reset, pass>=1 takes `x = anchor` (the prelude output),
# and the only other consumer of m_prev is the CrossPassMixer, which --no-mixer removes. So
# pass 1 is mathematically independent of pass 0, and pass 0's output never reaches the loss
# (only the final pass is weighted unless --multi-coda-ds). ctrl therefore computes
# core_with_LoRA(prelude(x)) -- i.e. it is a SINGLE-PASS LoRA baseline that happens to burn
# one wasted core pass. It isolates the training data from both recurrence and extra depth.
#
# Do NOT try a "--force-passes 1" arm: pass 0 always runs with the core adapter disabled
# (_set_core_lora_active(False)) and the coda adapter activates only when T > 1, so at T=1 no
# adapter is active, no gradient flows, and training is a silent no-op (gnorm == 0.000).
# Verified 2026-12-01 on both the local box and the rented A100.
# Authors' staged recipe (v2 warm-start -> v3 1A -> v3 1B), MTP/DFlash losses off (no such heads here).
cd /home/ubuntu/loopedqwen-src/loopedqwen
M=$1; ARM=$2; MEM=${3:-60}; SEED=${4:-0}
CODA=8
if [ $M = 9b ]; then B="--model ../models/Qwen3.5-9B --core-start 12 --core-end 20"
elif [ $M = 27b ]; then B="--model ../models/Qwen3.8-27B-8bit --core-start 24 --core-end 40"; CODA=12
elif [ $M = 30b ]; then B="--model ../models/Qwen3-30B-A3B-8bit --core-start 16 --core-end 32"; CODA=12
elif [ $M = 80b ]; then B="--model ../models/Qwen3-Next-80B-A3B-Thinking-4bit --core-start 16 --core-end 32"; CODA=12
# 80bt = the same model retrained THINKING-ONLY. Its template has no enable_thinking switch, so
# the stock recipe's Direct rows and reasoning-free latent tasks taught it an instruct mode it
# does not have (the first 80B run; see RESULTS.md). --thinking-only keeps only rows with
# reasoning, always rendered with <think>. Output goes to runs/v3_80bt_*; data is v3_80b.
elif [ $M = 80bt ]; then B="--model ../models/Qwen3-Next-80B-A3B-Thinking-4bit --core-start 16 --core-end 32 --thinking-only"; CODA=12
# gptoss = openai/gpt-oss-20b (MXFP4 experts, 8-bit elsewhere): 24 layers, 32 experts x 4 active,
# alternating sliding/full attention. Core 8-16 is 8 of 24 = 33%, as on the 30B. Reasoning is
# always on in its chat format, so it trains --thinking-only on the public-data set (v3_80b).
# a35 = Qwen3.5-35B-A3B, the same network as a3b (Qwen3.6) with the previous checkpoint's
# weights: identical geometry, identical data (v3_a3b), so only the checkpoint differs.
elif [ $M = a35 ]; then B="--model ../models/Qwen3.5-35B-A3B-8bit --core-start 16 --core-end 28"
elif [ $M = gptoss ]; then B="--model ../models/gpt-oss-20b-MXFP4-Q8 --core-start 8 --core-end 16 --thinking-only"
else B="--model ../models/Qwen3.6-35B-A3B-8bit --core-start 16 --core-end 28"; fi
if [ $ARM = ctrl ]; then K="--mode anchor_reset --no-mixer --force-passes 2 --lora-rank 24"
# glm = GLM-5.4-style loop (z.ai/blog/glm-5.4): a per-token damp gate on the OUTPUT of each pass, the
# first pass trained with the adapter on (not the frozen stock pass), no mixer, exactly two passes.
elif [ $ARM = glm ]; then K="--mode glm_gate --force-passes 2 --lora-rank 16"
# ocl = the old loop recipe with the open-channel connectors (upstream v4): RMS-matched bridge deltas and a
# 10x gate learning rate, LoRAs trained throughout on the same three-stage schedule. Same data, rank and steps as loop.
elif [ $ARM = ocl ]; then K="--max-train-passes 4 --lora-rank 16 --delta-rms-match --gate-lr 2.5e-3"
else K="--max-train-passes 4 --lora-rank 16"; fi
# A non-zero seed is a replication run: --seed drives both the data order / pass-depth sampling
# (python RNG) and the LoRA init (mlx RNG), so it is a genuinely independent training run. It
# gets its own output dir and log suffix so it cannot collide with the seed-0 results.
SFX=""; SEEDARG=""
if [ "$SEED" != "0" ]; then SFX="_s${SEED}"; SEEDARG="--seed $SEED"; fi
O=../runs/v3_${M}_${ARM}${SFX}; D=../data_gen/v3_$M
[ $M = 80bt ] && D=../data_gen/v3_80b
[ $M = gptoss ] && D=../data_gen/v3_80b
[ $M = a35 ] && D=../data_gen/v3_a3b
C="$B $K $SEEDARG --coda-lora-layers $CODA --lam-mtp 0 --lam-dflash 0 --grad-accum 2 --memory-limit-gb $MEM --auto-resume"
t() { ../.venv/bin/python -u train_loop.py "$@" || { sleep 30; ../.venv/bin/python -u train_loop.py "$@"; }; }
set -e
[ -f $O/v2/ckpt_600.safetensors ] || t $C --code-data data/distilled_coding.jsonl --steps 600 --seq-len 768 --thinking-mix 0.60 --ckpt-every 200 --out $O/v2 > ../logs/v3_${M}_${ARM}${SFX}_v2.log 2>&1
[ -f $O/s1a/ckpt_600.safetensors ] || t $C --resume $O/v2/ckpt_600.safetensors --code-data $D/sft_train_2k.jsonl --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --kl-on-direct --n-coding 200 --n-per-latent-task 200 --steps 600 --seq-len 2048 --delta-chunk-size 64 --lr 3e-5 --lora-lr 1e-5 --lam-kl 0.15 --thinking-mix 0.80 --ret-frac 0.25 --ckpt-every 150 --out $O/s1a > ../logs/v3_${M}_${ARM}${SFX}_s1a.log 2>&1
[ -f $O/s1b/ckpt_600.safetensors ] || t $C --resume $O/s1a/ckpt_600.safetensors --code-data $D/sft_train_4k_curated.jsonl --ext-coding-frac 0.95 --drop-truncated --respect-item-thinking --kl-on-all --match-effort-to-len --t2-prob 0.65 --n-coding 100 --n-per-latent-task 100 --steps 600 --seq-len 4096 --delta-chunk-size 128 --lr 2e-5 --lora-lr 7e-6 --lam-kl 0.20 --thinking-mix 0.80 --ret-frac 0.25 --ckpt-every 200 --out $O/s1b > ../logs/v3_${M}_${ARM}${SFX}_s1b.log 2>&1
