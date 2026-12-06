#!/bin/bash
# usage (local): eval_arm.sh <box> <local_port> <arm_name> <serve_arm> [ckpt_on_box] [passes]
# Serves one arm on the box, scores the held-out rows through the served model (cross-stack NLL), then runs the
# 150-item gsm8k_test / math500 / mmlupro thinking protocol through an ssh tunnel with tools/q4/q4_eval.py.
BOX=$1; PORT=$2; NAME=$3; SARM=$4; CK=$5; T=${6:-2}
cd /home/ubuntu/loopedqwen-src
mkdir -p runs/q4_$NAME/eval logs
timeout 1500 ssh -q $BOX "/root/lq/q4/wait_serve.sh $SARM $CK $T" | tail -3
pgrep -f "ssh -q -fN -L $PORT:localhost:8000 $BOX" > /dev/null || ssh -q -fN -L $PORT:localhost:8000 $BOX
curl -sf -m 10 localhost:$PORT/v1/models > /dev/null || { echo "SERVE FAILED $NAME"; exit 1; }
timeout 900 ssh -q $BOX "cd /root/lq/q4 && python3 vllm_nll.py /root/data/qwen4_35b_rows.jsonl 48" > runs/q4_$NAME/eval/served_val_nll.json 2>/dev/null
cat runs/q4_$NAME/eval/served_val_nll.json
.venv/bin/python -u tools/q4/q4_eval.py --base http://127.0.0.1:$PORT/v1 --arm $NAME --benches gsm8k_test,math500,mmlupro 2>&1 | grep "SUMMARY\|Error\|Traceback" 
echo "EVAL DONE $NAME"
