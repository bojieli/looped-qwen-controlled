#!/bin/bash
# Copy the generated v3_27b SFT files from the generation box to the A100, so both 27B arms
# train on byte-identical data. Routed through this box because the two rented machines have
# no direct link.
cd /home/ubuntu/loopedqwen-src
until ssh -o ConnectTimeout=20 loopq2 'grep -q "^DATA READY" /root/loopedqwen-src/logs/prep_27b.log' 2>/dev/null; do sleep 60; done
mkdir -p data_gen/v3_27b
rsync -az loopq2:/root/loopedqwen-src/data_gen/v3_27b/ data_gen/v3_27b/
rsync -az data_gen/v3_27b/ loopq-vast:/root/loopedqwen-src/data_gen/v3_27b/
md5sum data_gen/v3_27b/*.jsonl > logs/v3_27b.md5
ssh loopq2 'cd /root/loopedqwen-src && md5sum data_gen/v3_27b/*.jsonl' >> logs/v3_27b.md5
ssh loopq-vast 'cd /root/loopedqwen-src && md5sum data_gen/v3_27b/*.jsonl' >> logs/v3_27b.md5
echo "RELAY DONE" >> logs/v3_27b.md5
