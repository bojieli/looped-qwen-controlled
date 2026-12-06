#!/bin/bash
# Control arms: same data/recipe, no loop state (anchor reset, no mixers, fixed 2 passes), LoRA rank 24.
cd /home/ubuntu/loopedqwen-src/loopedqwen
COMMON="--coda-lora-layers 8 --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --kl-on-all --lam-kl 0.15 --lam-stop 0.05 --lam-mtp 0 --lam-dflash 0 --n-coding 200 --n-per-latent-task 200 --steps 800 --grad-accum 2 --seq-len 2048 --ret-frac 0.2 --lr 1e-4 --lora-lr 3e-5 --ckpt-every 400 --auto-resume --mode anchor_reset --no-mixer --force-passes 2 --lora-rank 24"
../.venv/bin/python -u train_loop.py --model ../models/Qwen3.6-35B-A3B-8bit --core-start 16 --core-end 28 --code-data ../data_gen/qwen36_a3b/train.jsonl --memory-limit-gb 60 $COMMON --out ../runs/a3b_ctrl > ../logs/train_a3b_ctrl.log 2>&1 &
../.venv/bin/python -u train_loop.py --model ../models/Qwen3.5-9B --core-start 12 --core-end 20 --code-data ../data_gen/qwen35_9b/train.jsonl $COMMON --out ../runs/9b_ctrl > ../logs/train_9b_ctrl.log 2>&1 &
wait
cd ..
A=models/Qwen3.6-35B-A3B-8bit; N=models/Qwen3.5-9B
tools/run_eval.sh $A runs/a3b_ctrl/ckpt_800.safetensors 2 runs/a3b_eval/ctrl800 quick > logs/q_a3b_ctrl.log 2>&1 &
tools/run_eval.sh $N runs/9b_ctrl/ckpt_800.safetensors 2 runs/9b_eval/ctrl800 quick > logs/q_9b_ctrl.log 2>&1 &
wait
