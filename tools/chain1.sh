#!/bin/bash
# After 9B vLLM trace generation exits: build the 9B training set, then run A3B trace
# generation (MLX) and 9B looped training side by side.
cd /home/ubuntu/loopedqwen-src
tail --pid=3451712 -f /dev/null
sleep 10
.venv/bin/python tools/build_sft.py --gen data_gen/qwen35_9b --model models/Qwen3.5-9B --seq-len 2048 > logs/build_9b.log 2>&1
nohup .venv/bin/python -u tools/gen_onpolicy_mlx.py --model models/Qwen3.6-35B-A3B-8bit --out data_gen/qwen36_a3b --scale 0.4 --batch-size 32 > logs/gen_a3b.log 2>&1 &
cd loopedqwen
nohup ../.venv/bin/python -u train_loop.py --model ../models/Qwen3.5-9B --core-start 12 --core-end 20 --coda-lora-layers 8 \
  --code-data ../data_gen/qwen35_9b/train.jsonl --ext-coding-frac 0.85 --drop-truncated --respect-item-thinking \
  --kl-on-all --lam-kl 0.15 --lam-stop 0.05 --lam-mtp 0 --lam-dflash 0 --n-coding 200 --n-per-latent-task 200 \
  --steps 800 --grad-accum 2 --seq-len 2048 --max-train-passes 3 --t2-prob 0.5 --ret-frac 0.2 \
  --lr 1e-4 --lora-lr 3e-5 --ckpt-every 200 --memory-limit-gb 40 --auto-resume --out ../runs/9b_loop > ../logs/train_9b_loop.log 2>&1 &
wait
