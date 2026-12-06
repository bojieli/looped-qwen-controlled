#!/bin/bash
# local: gen_chain.sh <box> <shard>  -- after the box's running phase-1 job: code pool phase 1, then phase 2 for all three pools
B=$1; S=$2; cd /home/ubuntu/loopedqwen-src
until grep -q "SHARD DONE q1_$S " runs/q4c_logs/gen_q1.log; do sleep 30; done
GENARGS="--limit 900" q4c/gen_driver2.sh 1 "$B:$S" 4 pool3.jsonl c
GENARGS="" q4c/gen_driver2.sh 2 "$B:$S" 4 pool.jsonl p
GENARGS="--max-eligible 600" q4c/gen_driver2.sh 2 "$B:$S" 4 pool3.jsonl c
GENARGS="--max-eligible 500" q4c/gen_driver2.sh 2 "$B:$S" 4 pool2.jsonl q
echo "CHAIN DONE $B $S"
