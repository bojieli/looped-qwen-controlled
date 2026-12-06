#!/bin/bash
# usage (on the box): wait_serve.sh <arm> [ckpt] [passes]   -- (re)start server, wait until ready
(setsid nohup /root/lq/q4/serve.sh "$@" > /dev/null 2>&1 < /dev/null &)
sleep 15
for i in $(seq 120); do
  curl -sf -m 5 localhost:8000/v1/models > /dev/null && { echo READY; exit 0; }
  pgrep -f "[v]llm serve" > /dev/null || { echo "SERVER DIED"; tail -30 /root/logs/serve_$1.log; exit 1; }
  sleep 10
done
echo TIMEOUT; exit 1
