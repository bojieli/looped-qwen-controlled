#!/bin/bash
# usage (local, nohup): recheck_driver.sh <box> "<tag>:<kind>[:<run name>] ..."   kind = stock|ctrl|loop|glm
# Runs upstream's LiveCodeBench v6 (60) + AIME 2024/2025 harness on the box for each arm, then pulls the rows.
BOX=$1; SPECS=$2
cd /home/ubuntu/loopedqwen-src
rsync -a -e "ssh -q" q4/recheck q4/recheck_arm.sh $BOX:/root/lq/q4/
for spec in $SPECS; do
  IFS=: read -r TAG KIND RUN <<< "$spec"
  CK=none; [ -n "$RUN" ] && CK=/root/runs/$RUN/ckpt_best_alesha_v3.safetensors
  until [ "$(timeout 60 ssh -q $BOX 'pgrep -f "[t]rain_fp8_sft_q4.py|[v]llm serve|[v]llm_eval_recheck" | wc -l')" = "0" ]; do sleep 60; done
  timeout 30 ssh -q $BOX "(setsid nohup /root/lq/q4/recheck_arm.sh $TAG $KIND $CK > /dev/null 2>&1 < /dev/null &); echo started $TAG"
  sleep 60
  until timeout 60 ssh -q $BOX "grep -q 'RECHECK $TAG EXIT' /root/logs/recheck_$TAG.log" 2>/dev/null; do sleep 60; done
  mkdir -p runs/q4_recheck_train
  rsync -a -e "ssh -q" --include="*_${TAG}.jsonl" --include="*_${TAG}.summary.json" --exclude="*" $BOX:/root/recheck/r0/ runs/q4_recheck_train/
  timeout 60 ssh -q $BOX "tail -n 1 /root/logs/recheck_$TAG.log"
  cat runs/q4_recheck_train/*_${TAG}.summary.json 2>/dev/null | cut -c1-300
  echo; echo "RECHECK DONE $TAG"
done
echo "RECHECK DRIVER DONE $BOX"
