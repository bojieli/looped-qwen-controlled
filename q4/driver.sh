#!/bin/bash
# usage (local, nohup): driver.sh <box> <local_port> "<arm>:<seed> ..." [stock]
# For each arm in order: train on the box (skipped if already trained or training), then evaluate it there
# (ckpt_best by held-out NLL, chosen before any benchmark was run). Optional stock eval after the first arm.
BOX=$1; PORT=$2; SPECS=$3; STOCK=$4
cd /home/ubuntu/loopedqwen-src
r() { timeout 60 ssh -q $BOX "$@" 2>/dev/null; }
wait_train() { until [ "$(r 'pgrep -f "[t]rain_fp8_sft_q4.py" | wc -l')" = "0" ]; do sleep 60; done; }
first=1
for spec in $SPECS; do
  ARM=${spec%%:*}; SEED=${spec##*:}; NAME=${ARM}_s${SEED}
  wait_train
  if ! r "grep -q 'TRAIN EXIT' /root/logs/train_${NAME}.log"; then
    r "(setsid nohup /root/lq/q4/run_train.sh $ARM $SEED > /dev/null 2>&1 < /dev/null &); echo started"
    sleep 90; wait_train
  fi
  r "tail -1 /root/logs/train_${NAME}.log"
  # pull the run (small files; checkpoints are a few hundred MB at most)
  mkdir -p runs/q4_$NAME/train
  rsync -a -e "ssh -q" --include="metrics.jsonl" --include="ckpt_best*" --include="ckpt_final*" --exclude="*" $BOX:/root/runs/q4_$NAME/ runs/q4_$NAME/train/
  rsync -a -e "ssh -q" $BOX:/root/logs/train_${NAME}.log runs/q4_$NAME/train/
  CK=/root/runs/q4_$NAME/ckpt_best_alesha_v3.safetensors
  r "ls $CK" > /dev/null || { echo "NO CKPT $NAME"; continue; }
  case $ARM in old|ocB) SARM=oc ;; ctrl240) SARM=ctrl ;; *) SARM=$ARM ;; esac
  q4/eval_arm.sh $BOX $PORT $NAME $SARM $CK 2
  [ "$ARM" = oc ] && q4/eval_arm.sh $BOX $PORT ${NAME}_T3 oc $CK 3
  if [ -n "$STOCK" ] && [ $first = 1 ]; then q4/eval_arm.sh $BOX $PORT stock_tr stock; fi
  first=0
  r 'for p in $(pgrep -f "[v]llm serve"); do kill $p; done; sleep 8; for p in $(pgrep -f "VLLM::[E]ngineCore"); do kill $p; done; until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 3; done'
done
echo "DRIVER DONE $BOX"
