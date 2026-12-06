#!/bin/bash
# A3B stock full eval was OOM-killed while sharing the GPU with the loop eval; rerun it alone after chain5.
cd /home/ubuntu/loopedqwen-src
while pgrep -f "bash tools/chain5.sh" >/dev/null; do sleep 20; done
tools/run_eval.sh models/Qwen3.6-35B-A3B-8bit none 1 runs/a3b_eval/stock full > logs/f_a3b_stock2.log 2>&1
