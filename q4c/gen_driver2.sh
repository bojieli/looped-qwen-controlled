#!/bin/bash
# local: gen_driver2.sh <phase> "<box:shard> ..." <nshards> <pool file name> <tag>
# Like gen_driver.sh but for a named pool/tag, and it waits until the box has no generator running.
PH=$1; SPECS=$2; N=$3; POOL=$4; TAG=$5; cd /home/ubuntu/loopedqwen-src; mkdir -p data_gen/q4c/shards
P1=$(for i in $(seq 0 $((N-1))); do printf "/root/data/${TAG}1_%d.jsonl," $i; done | sed 's/,$//')
for spec in $SPECS; do
  BOX=${spec%%:*}; SH=${spec##*:}; O=${TAG}${PH}_$SH
  ( until grep -q "BOX READY" runs/q4c_logs/bring_$BOX.log 2>/dev/null; do sleep 20; done
    sleep $((RANDOM % 20 + 150))
    until [ "$(timeout 30 ssh -q $BOX 'pgrep -f "[g]en.py" | wc -l')" = "0" ]; do sleep 60; done
    rsync -a -e "ssh -q" q4c/ $BOX:/root/lq/q4/; rsync -a -e "ssh -q" data_gen/q4c/$POOL $BOX:/root/data/$POOL
    [ $PH = 2 ] && rsync -a -e "ssh -q" data_gen/q4c/shards/${TAG}1_*.jsonl $BOX:/root/data/
    EXTRA=""; [ $PH = 2 ] && EXTRA="--p1 $P1"
    timeout 30 ssh -q $BOX "(setsid nohup bash -c 'cd /tmp; for t in 1 2 3; do python3 -u /root/lq/q4/gen.py --pool /root/data/$POOL --phase $PH --shard $SH/$N $EXTRA $GENARGS --out /root/data/$O.jsonl >> /root/logs/gen_$O.log 2>&1 && break; sleep 20; done; echo GEN $O FINISHED >> /root/logs/gen_$O.log' > /dev/null 2>&1 < /dev/null &); echo started"
    sleep 120
    until timeout 30 ssh -q $BOX "grep -q 'GEN $O FINISHED' /root/logs/gen_$O.log" 2>/dev/null; do
      rsync -a -e "ssh -q" $BOX:/root/data/$O.jsonl data_gen/q4c/shards/ 2>/dev/null; sleep 240; done
    rsync -a -e "ssh -q" $BOX:/root/data/$O.jsonl data_gen/q4c/shards/
    echo "SHARD DONE $O $BOX $(wc -l < data_gen/q4c/shards/$O.jsonl) rows; $(timeout 30 ssh -q $BOX "grep gen_tok /root/logs/gen_$O.log | tail -n 1")" ) &
done
wait; echo "GEN $TAG PHASE $PH DONE"
