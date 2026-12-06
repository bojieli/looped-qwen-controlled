#!/bin/bash
# Re-run of the 9B control arm (first attempt was OOM-killed by a concurrent eval), then its quick eval.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "out runs/9b_eval/stock" >/dev/null; do sleep 10; done
cd loopedqwen
../.venv/bin/python -u train_loop.py --model ../models/Qwen3.5-9B --core-start 12 --core-end 20 --code-data ../data_gen/qwen35_9b/train.jsonl --coda-lora-layers 8 --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking --kl-on-all --lam-kl 0.15 --lam-stop 0.05 --lam-mtp 0 --lam-dflash 0 --n-coding 200 --n-per-latent-task 200 --steps 800 --grad-accum 2 --seq-len 2048 --ret-frac 0.2 --lr 1e-4 --lora-lr 3e-5 --ckpt-every 200 --auto-resume --mode anchor_reset --no-mixer --force-passes 2 --lora-rank 24 --out ../runs/9b_ctrl > ../logs/train_9b_ctrl2.log 2>&1
cd ..
tools/run_eval.sh models/Qwen3.5-9B runs/9b_ctrl/ckpt_800.safetensors 2 runs/9b_eval/ctrl800 quick > logs/q_9b_ctrl.log 2>&1
