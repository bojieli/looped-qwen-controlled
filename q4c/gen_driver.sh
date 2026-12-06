#!/bin/bash
# local: gen_driver.sh <phase> "<box:shard> ..." <nshards>   -- run one generation phase on several boxes, pull shard outputs
PH=$1; SPECS=$2; N=$3; cd /home/ubuntu/loopedqwen-src; mkdir -p data_gen/q4c/shards
P1=$(for i in $(seq 0 $((N-1))); do printf "/root/data/p1_%d.jsonl," $i; done | sed 's/,$//')
for spec in $SPECS; do
  BOX=${spec%%:*}; SH=${spec##*:}
  ( until grep -q "BOX READY" runs/q4c_logs/bring_$BOX.log 2>/dev/null; do sleep 20; done
    rsync -a -e "ssh -q" q4c/ $BOX:/root/lq/q4/; rsync -a -e "ssh -q" data_gen/q4c/pool.jsonl $BOX:/root/data/pool.jsonl
    [ $PH = 2 ] && rsync -a -e "ssh -q" data_gen/q4c/shards/p1_*.jsonl $BOX:/root/data/
    EXTRA=""; [ $PH = 2 ] && EXTRA="--p1 $P1"
    timeout 30 ssh -q $BOX "(setsid nohup bash -c 'cd /tmp; for t in 1 2 3; do python3 -u /root/lq/q4/gen.py --pool /root/data/pool.jsonl --phase $PH --shard $SH/$N $EXTRA --out /root/data/p${PH}_$SH.jsonl >> /root/logs/gen_p${PH}_$SH.log 2>&1 && break; sleep 20; done; echo GEN P$PH $SH FINISHED >> /root/logs/gen_p${PH}_$SH.log' > /dev/null 2>&1 < /dev/null &); echo started"
    sleep 120
    until timeout 30 ssh -q $BOX "grep -q 'GEN P$PH $SH FINISHED' /root/logs/gen_p${PH}_$SH.log" 2>/dev/null; do
      rsync -a -e "ssh -q" $BOX:/root/data/p${PH}_$SH.jsonl data_gen/q4c/shards/ 2>/dev/null; sleep 240; done
    rsync -a -e "ssh -q" $BOX:/root/data/p${PH}_$SH.jsonl data_gen/q4c/shards/
    echo "SHARD DONE p$PH $SH $BOX $(wc -l < data_gen/q4c/shards/p${PH}_$SH.jsonl) rows; $(timeout 30 ssh -q $BOX "grep gen_tok /root/logs/gen_p${PH}_$SH.log | tail -n 1")" ) &
done
wait; echo "GEN PHASE $PH DONE"
