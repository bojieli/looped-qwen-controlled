#!/bin/bash
# Serve one arm at a time on the q4-eval box, evaluate through the ssh tunnel (local port 18000).
# usage: run_arms.sh "<arm> ..."  [extra q4_eval.py args...]
cd /home/ubuntu/loopedqwen-src
ARMS=$1; shift
CK=/root/q4loop/ckpt_best_alesha_v3.safetensors
for ARM in $ARMS; do
  ssh q4-eval 'for p in $(pgrep -f "[v]llm serve"); do kill $p; done; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 3; done' 2>/dev/null
  timeout 20 ssh q4-eval "nohup setsid /root/q4_serve.sh $ARM $CK </dev/null >/dev/null 2>&1 &" 2>/dev/null
  for i in $(seq 90); do curl -sf -m 5 localhost:18000/v1/models >/dev/null && break; sleep 10; done
  curl -sf -m 5 localhost:18000/v1/models >/dev/null || { echo "SERVE FAILED $ARM"; continue; }
  .venv/bin/python -u tools/q4/q4_eval.py --base http://127.0.0.1:18000/v1 --arm $ARM "$@"
done
echo "ARMS DONE $ARMS"
