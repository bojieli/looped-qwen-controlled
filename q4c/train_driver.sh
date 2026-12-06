#!/bin/bash
# local: train_driver.sh <box> "<arm:seed ...>" [stock|stocklow]  -- anchors, then train->eval pipeline on the box; sync until finished
BOX=$1; SPECS=$2; ST=$3; cd /home/ubuntu/loopedqwen-src
until [ -s data_gen/q4c/qwen4_35b_rows.jsonl ]; do sleep 20; done
rsync -a -e "ssh -q" q4c/ $BOX:/root/lq/q4/
rsync -a -e "ssh -q" data_gen/q4c/qwen4_35b_rows.jsonl $BOX:/root/data/qwen4_35b_rows.jsonl
rsync -a -e "ssh -q" data_gen/q4c/traces.jsonl $BOX:/root/data/traces.jsonl
timeout 30 ssh -q $BOX "(setsid nohup bash -c '/root/lq/q4/prep_box.sh > /root/logs/anchors.log 2>&1 && /root/lq/q4/install_glm_plugin.sh && /root/lq/q4/box_pipeline.sh \"$SPECS\" $ST' > /root/logs/pipeline.out 2>&1 < /dev/null &); echo started"
sync() {
  mkdir -p runs/q4c_eval runs/q4c_logs/$BOX
  rsync -a -e "ssh -q" --include='r*/' --include='*.jsonl' --include='*.summary.json' --exclude='*' $BOX:/root/q4c_eval/ runs/q4c_eval/ 2>/dev/null
  rsync -a -e "ssh -q" --include='q4c_*/' --include='metrics.jsonl' --include='ckpt_best*' --exclude='*' $BOX:/root/runs/ runs/q4c_train/ 2>/dev/null
  rsync -a -e "ssh -q" --include='train_*.log' --include='pipeline.log' --include='glm_identity.out' --include='anchors.log' --exclude='*' $BOX:/root/logs/ runs/q4c_logs/$BOX/ 2>/dev/null; }
sleep 300
until grep -q "PIPELINE FINISHED" runs/q4c_logs/$BOX/pipeline.log 2>/dev/null; do sync; sleep 300; done
sync; echo "DRIVER DONE $BOX"
