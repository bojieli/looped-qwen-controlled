#!/bin/bash
# pushmodel_a35.sh <host> <arm> <seed>: replace a stalled HF download with an rsync of the local copy, relaunch a35.sh
H=$1; ARM=$2; SEED=$3; cd /home/ubuntu/loopedqwen-src
until timeout 60 ssh -o ConnectTimeout=20 $H 'for p in $(pgrep -f "tools/[a]35.sh") $(pgrep -f "[s]napshot_download"); do kill $p; done; rm -f /root/speedtest.bin; rm -rf /root/loopedqwen-src/models/Qwen3.5-35B-A3B-8bit/.cache; true'; do sleep 20; done
until rsync -a --inplace --partial models/Qwen3.5-35B-A3B-8bit/ $H:/root/loopedqwen-src/models/Qwen3.5-35B-A3B-8bit/; do sleep 20; done
until timeout 60 ssh $H "cd /root/loopedqwen-src && { pgrep -f 'tools/[a]35.sh' >/dev/null || { nohup setsid tools/a35.sh $ARM $SEED > logs/a35.out 2>&1 </dev/null & sleep 1; }; }; echo $H relaunched"; do sleep 20; done
