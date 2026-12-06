#!/bin/bash
# Full recheck queue: 3 repeats of stock, T=3 (omega 0, the headline arm) and T=3+LoopCD 0.15; then one-pass control and T=2 once.
R=/root/run_one.sh
for K in 0 1 2; do
  $R w1 $K "stock_t1|none|0.0"
  $R w3 $K "v41_t3|CKPT|0.0;v41_t3_cd015|CKPT|0.15"
done
$R w1 0 "stock_t1|none|0.0;v41_d1_lora|CKPT|0.0"
$R w2 0 "v41_t2|CKPT|0.0"
echo "QUEUE DONE" >> /root/logs/queue.log
