#!/bin/bash
# rows + boundary-12 anchors, upstream Stage 2A commands unchanged
set -ex
cd /workspace/loopedqwen
python3 -u scripts/build_qwen4_anchor_rows.py --model-path /root/model --traces-jsonl /root/data/traces.jsonl \
  --out-jsonl /root/data/qwen4_35b_rows.jsonl --max-seq-len 8192
PYTHONPATH=/workspace/loopedqwen-next/src:/workspace/loopedqwen-next python3 -u /workspace/loopedqwen-next/scripts/produce_fp8_anchors.py \
  --model-path /root/model --rows-jsonl /root/data/qwen4_35b_rows.jsonl --anchor-store /root/anchors_qwen4_b12 \
  --core-start 12 --max-seq-len 8192
echo ANCHORS DONE
