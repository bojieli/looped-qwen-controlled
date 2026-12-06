#!/bin/bash
# Local queue: after the 27B adapter thinking eval -> A3B loop staged training,
# with the (small) 27B stock thinking reference alongside.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "bash tools/chain5.sh" >/dev/null; do sleep 20; done
.venv/bin/python -u tools/eval_suite.py --model models/Qwen3.8-27B-8bit --passes 1 --benches mmlupro:100:think,math500:100:think --out runs/27b_eval/stock --batch-size 16 --think-max-tokens 8192 > logs/t_27b_stock2.log 2>&1 &
tools/v3_stage.sh a3b loop 56 > logs/stage_a3b_loop.out 2>&1
wait
