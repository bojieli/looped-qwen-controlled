#!/bin/bash
# Compression-targeted retrain: shortest-correct traces, stock-anchoring relaxed; loop + no-loop control.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "bash tools/chain5.sh" >/dev/null; do sleep 20; done
N=models/Qwen3.5-9B; A=models/Qwen3.6-35B-A3B-8bit
python3 tools/gen_short.py --model $N --old data_gen/qwen35_9b --out data_gen/qwen35_9b_short > logs/gens_9b.log 2>&1
python3 tools/gen_short.py --model models/Qwen3.6-35B-A3B-FP8 --old data_gen/qwen36_a3b --out data_gen/qwen36_a3b_short > logs/gens_a3b.log 2>&1
.venv/bin/python tools/build_sft.py --gen data_gen/qwen35_9b_short --model $N --seq-len 2048 > logs/builds_9b.log 2>&1
.venv/bin/python tools/build_sft.py --gen data_gen/qwen36_a3b_short --model $A --seq-len 2048 > logs/builds_a3b.log 2>&1
# 27B stock thinking reference (OOM'd when sharing the GPU) - alone
.venv/bin/python -u tools/eval_suite.py --model models/Qwen3.8-27B-8bit --passes 1 --benches mmlupro:100:think,math500:100:think --out runs/27b_eval/stock --batch-size 24 --think-max-tokens 8192 > logs/t_27b_stock2.log 2>&1
cd loopedqwen
C="--coda-lora-layers 8 --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --lam-kl 0.05 --lam-stop 0 --lam-mtp 0 --lam-dflash 0 --n-coding 200 --n-per-latent-task 200 --steps 800 --grad-accum 2 --seq-len 2048 --ret-frac 0.2 --lr 1e-4 --lora-lr 3e-5 --ckpt-every 400 --auto-resume"
L="--max-train-passes 3 --t2-prob 0.5"
K="--mode anchor_reset --no-mixer --force-passes 2 --lora-rank 24"
PA="--model ../$A --core-start 16 --core-end 28 --code-data ../data_gen/qwen36_a3b_short/train.jsonl --memory-limit-gb 60"
PN="--model ../$N --core-start 12 --core-end 20 --code-data ../data_gen/qwen35_9b_short/train.jsonl"
t() { ../.venv/bin/python -u train_loop.py "$@" || { sleep 30; ../.venv/bin/python -u train_loop.py "$@"; }; }
t $PA $C $L --out ../runs/a3b_short_loop > ../logs/train_a3b_short_loop.log 2>&1 &
t $PN $C $L --out ../runs/9b_short_loop > ../logs/train_9b_short_loop.log 2>&1 &
wait
t $PA $C $K --out ../runs/a3b_short_ctrl > ../logs/train_a3b_short_ctrl.log 2>&1 &
t $PN $C $K --out ../runs/9b_short_ctrl > ../logs/train_9b_short_ctrl.log 2>&1 &
wait
