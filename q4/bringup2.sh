#!/bin/bash
# usage (local, nohup): bringup2.sh <box> <port> "<train specs>" "<recheck specs>" "<run names whose local ckpt_best to upload>"
BOX=$1; PORT=$2; SPECS=$3; RSPECS=$4; UP=$5
cd /home/ubuntu/loopedqwen-src
until timeout 12 ssh -q -o ConnectTimeout=8 $BOX 'echo UP' 2>/dev/null | grep -q UP; do sleep 30; done
rsync -a -e "ssh -q" --relative q4/ tools/benchlib.py $BOX:/root/lq/
ssh -q $BOX 'mkdir -p /root/logs /root/data /root/runs'
rsync -a -e "ssh -q" data_gen/q4/sft_verified_qwen4_35b.jsonl $BOX:/root/data/traces.jsonl
rsync -a -e "ssh -q" data_gen/q4/qwen4_35b_rows.jsonl $BOX:/root/data/
for n in $UP; do ssh -q $BOX "mkdir -p /root/runs/$n"; rsync -a -e "ssh -q" runs/$n/train/ckpt_best_alesha_v3.safetensors runs/$n/train/ckpt_best_alesha_v3.json $BOX:/root/runs/$n/; done
ANCH="true"; [ -n "$SPECS" ] && ANCH="cd /workspace/loopedqwen && PYTHONPATH=/workspace/loopedqwen-next/src:/workspace/loopedqwen-next python3 -u /workspace/loopedqwen-next/scripts/produce_fp8_anchors.py --model-path /root/model --rows-jsonl /root/data/qwen4_35b_rows.jsonl --anchor-store /root/anchors_qwen4_b12 --core-start 12 --max-seq-len 8192"
timeout 20 ssh -q $BOX "(setsid nohup bash -c '/root/lq/q4/setup_box.sh && $ANCH && /root/lq/q4/install_glm_plugin.sh && echo BOX READY' > /root/logs/setup.log 2>&1 < /dev/null &); echo started"
until timeout 20 ssh -q $BOX 'grep -q "BOX READY" /root/logs/setup.log' 2>/dev/null; do sleep 30; done
echo "BOX READY $BOX"
[ -n "$SPECS" ] && q4/driver.sh $BOX $PORT "$SPECS"
q4/recheck_driver.sh $BOX "$RSPECS"
echo "ALL DONE $BOX"
