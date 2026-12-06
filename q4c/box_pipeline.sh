#!/bin/bash
# usage (on the box, nohup): box_pipeline.sh "<arm>:<seed> ..." [stock]   -- train -> evaluate each arm in order, then stock if asked
cd /root
for spec in $1; do
  ARM=${spec%%:*}; SEED=${spec##*:}; N=${ARM}_s${SEED}
  if [ $ARM = glm ] && [ ! -s /root/logs/glm_identity.out ]; then
    PYTHONPATH=/root/lq/q4:/workspace/loopedqwen-next/src:/workspace/loopedqwen-next python3 /root/lq/q4/glm_identity.py /root/model /root/anchors_qwen4_b12 > /root/logs/glm_identity.out 2> /root/logs/glm_identity.err
  fi
  grep -q "TRAIN EXIT 0" /root/logs/train_$N.log 2>/dev/null || /root/lq/q4/run_train.sh $ARM $SEED
  echo "TRAIN $N DONE $(tail -n 1 /root/logs/train_$N.log)" >> /root/logs/pipeline.log
  CK=/root/runs/q4c_$N/ckpt_best_alesha_v3.safetensors
  [ -f $CK ] || { echo "NO CKPT $N" >> /root/logs/pipeline.log; continue; }
  case $ARM in ctrl) K=ctrl ;; glm) K=glm ;; *) K=loop ;; esac
  /root/lq/q4/eval_arm.sh $N $K $CK
done
[ "$2" = stock ] && /root/lq/q4/eval_arm.sh stock stock
[ "$2" = stocklow ] && /root/lq/q4/eval_arm.sh stocklow stocklow
echo "PIPELINE FINISHED" >> /root/logs/pipeline.log
