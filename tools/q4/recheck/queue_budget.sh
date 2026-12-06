#!/bin/bash
# Budgeted recheck: 3 repeats of stock and T=3 (LoopCD off), thinking budget 24,576 of total cap 28,672.
while pgrep -f "[q]ueue.sh" > /dev/null; do sleep 20; done
R=/root/run_one_budget.sh
for K in 0 1 2; do
  $R w1 $K "stock_t1|none|0.0"
  $R w3 $K "v41_t3|CKPT|0.0"
done
echo "BQUEUE DONE" >> /root/logs/queue.log
