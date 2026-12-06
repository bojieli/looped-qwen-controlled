#!/bin/bash
# After chain3: 27B thinking-mode reference check (token compression) with the article's adapter.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "bash tools/chain3.sh" >/dev/null; do sleep 20; done
R=models/Qwen3.8-27B-8bit; RA=models/Looped-Qwen3.8-27B-adapter/v3.1/ckpt_200.safetensors
B="mmlupro:100:think,math500:100:think"
.venv/bin/python -u tools/eval_suite.py --model $R --passes 1 --benches $B --out runs/27b_eval/stock --batch-size 24 --think-max-tokens 8192 > logs/t_27b_stock.log 2>&1 &
.venv/bin/python -u tools/eval_suite.py --model $R --checkpoint $RA --passes 3,2 --benches $B --out runs/27b_eval/loop --batch-size 24 --think-max-tokens 8192 > logs/t_27b_loop.log 2>&1 &
wait
