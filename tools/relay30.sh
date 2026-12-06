#!/bin/bash
# Relay the generated v3_30b SFT files from the generation box to the other rented box, so both
# 30B arms train on byte-identical data. Routed through this box because the two rentals have no
# direct link. md5s of all three copies are logged.
cd /home/ubuntu/loopedqwen-src
until ssh -o ConnectTimeout=20 loopq2 'grep -q "^DATA READY" /root/loopedqwen-src/logs/prep_30b.log' 2>/dev/null; do sleep 120; done
mkdir -p data_gen/v3_30b
rsync -az loopq2:/root/loopedqwen-src/data_gen/v3_30b/ data_gen/v3_30b/
rsync -az data_gen/v3_30b/ loopq-vast:/root/loopedqwen-src/data_gen/v3_30b/
{ md5sum data_gen/v3_30b/*.jsonl
  ssh loopq2 'cd /root/loopedqwen-src && md5sum data_gen/v3_30b/*.jsonl'
  ssh loopq-vast 'cd /root/loopedqwen-src && md5sum data_gen/v3_30b/*.jsonl'
  echo "RELAY DONE"; } > logs/v3_30b.md5 2>&1
