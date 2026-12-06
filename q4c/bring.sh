#!/bin/bash
# usage (local): bring.sh <box>  -- wait for ssh, sync code + data, run environment setup (model download) in the background on the box
BOX=$1
cd /home/ubuntu/loopedqwen-src
until timeout 12 ssh -q -o ConnectTimeout=8 $BOX 'echo UP' 2>/dev/null | grep -q UP; do sleep 30; done
ssh -q $BOX 'mkdir -p /root/lq/q4 /root/lq/tools /root/lq/data_ext /root/logs /root/data /root/runs'
rsync -a -e "ssh -q" q4c/ $BOX:/root/lq/q4/
rsync -a -e "ssh -q" tools/benchlib.py $BOX:/root/lq/tools/
rsync -a -e "ssh -q" data_ext/math500.jsonl data_ext/lc_train.jsonl data_ext/math_train_*.parquet $BOX:/root/lq/data_ext/
timeout 20 ssh -q $BOX "(setsid nohup bash -c '/root/lq/q4/setup_box.sh && /root/lq/q4/install_glm_plugin.sh && echo BOX READY' > /root/logs/setup.log 2>&1 < /dev/null &); echo started"
until timeout 20 ssh -q $BOX 'grep -q "BOX READY" /root/logs/setup.log' 2>/dev/null; do sleep 30; done
echo "BOX READY $BOX"
