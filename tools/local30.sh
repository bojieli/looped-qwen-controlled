#!/bin/bash
# 30B control arm on the local card. This box downloads from HuggingFace at only 633 KB/s
# (14h for 31GB), but pulls from a rented box at ~19 MB/s (~28 min), so the fastest GPU here
# is usable after all -- it just has to get its weights via a rental.
#
# The paired recurrent arm trains on the generation box from byte-identical data.
cd /home/ubuntu/loopedqwen-src
[ -f models/Qwen3-30B-A3B-8bit/config.json ] || {
  mkdir -p models/Qwen3-30B-A3B-8bit
  rsync -az --partial loopq-vast:/root/loopedqwen-src/models/Qwen3-30B-A3B-8bit/ \
        models/Qwen3-30B-A3B-8bit/ >> logs/pull_30b.log 2>&1
}
until [ -s data_gen/v3_30b/sft_train_4k_curated.jsonl ] && [ -s data_gen/v3_30b/sft_train_2k.jsonl ]; do sleep 120; done
tools/v3_stage.sh 30b ctrl 80 > logs/stage_30b_ctrl_local.out 2>&1
