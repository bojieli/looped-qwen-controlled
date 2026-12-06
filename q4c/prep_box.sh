#!/bin/bash
# on the box: anchors for the shared rows file (rows are built once on one box and copied, so every box trains on identical rows)
set -ex
cd /workspace/loopedqwen
if [ ! -s /root/data/qwen4_35b_rows.jsonl ]; then
  python3 -u /root/lq/q4/build_rows_q4c.py --model-path /root/model --traces-jsonl /root/data/traces.jsonl \
    --out-jsonl /root/data/qwen4_35b_rows.jsonl --max-seq-len 8192 --max-think 4000 --max-direct 1300
fi
PYTHONPATH=/workspace/loopedqwen-next/src:/workspace/loopedqwen-next python3 -u /workspace/loopedqwen-next/scripts/produce_fp8_anchors.py \
  --model-path /root/model --rows-jsonl /root/data/qwen4_35b_rows.jsonl --anchor-store /root/anchors_qwen4_b12 \
  --core-start 12 --max-seq-len 8192
echo ANCHORS DONE
