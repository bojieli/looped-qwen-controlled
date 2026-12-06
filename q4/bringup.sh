#!/bin/bash
# usage (local, nohup): bringup.sh <box> <local_port> "<arm>:<seed> ..."
# Waits for a fresh box, installs the environment, rebuilds anchors from the SAME rows file, then runs the driver.
BOX=$1; PORT=$2; SPECS=$3
cd /home/ubuntu/loopedqwen-src
until timeout 12 ssh -q -o ConnectTimeout=8 $BOX 'echo UP' 2>/dev/null | grep -q UP; do sleep 30; done
rsync -a -e "ssh -q" --relative q4/ tools/benchlib.py $BOX:/root/lq/
ssh -q $BOX 'mkdir -p /root/logs /root/data'
rsync -a -e "ssh -q" data_gen/q4/sft_verified_qwen4_35b.jsonl $BOX:/root/data/traces.jsonl
rsync -a -e "ssh -q" data_gen/q4/qwen4_35b_rows.jsonl $BOX:/root/data/
timeout 20 ssh -q $BOX '(setsid nohup bash -c "/root/lq/q4/setup_box.sh && cd /workspace/loopedqwen && PYTHONPATH=/workspace/loopedqwen-next/src:/workspace/loopedqwen-next python3 -u /workspace/loopedqwen-next/scripts/produce_fp8_anchors.py --model-path /root/model --rows-jsonl /root/data/qwen4_35b_rows.jsonl --anchor-store /root/anchors_qwen4_b12 --core-start 12 --max-seq-len 8192 && /root/lq/q4/install_glm_plugin.sh && echo BOX READY" > /root/logs/setup.log 2>&1 < /dev/null &); echo started'
until timeout 20 ssh -q $BOX 'grep -q "BOX READY" /root/logs/setup.log' 2>/dev/null; do sleep 30; done
echo "BOX READY $BOX"
exec q4/driver.sh $BOX $PORT "$SPECS"
