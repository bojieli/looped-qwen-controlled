#!/bin/bash
# usage: queue.sh "<arm>:<seed> ..."  -- waits for any running trainer, then runs the listed arms in order
while pgrep -f "[t]rain_fp8_sft_q4.py" > /dev/null; do sleep 20; done
for spec in $1; do
  /root/lq/q4/run_train.sh ${spec%%:*} ${spec##*:}
done
echo QUEUE DONE >> /root/logs/queue.log
