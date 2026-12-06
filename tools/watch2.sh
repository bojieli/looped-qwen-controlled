#!/bin/bash
# Watcher for the second batch of rentals (80B thinking-only retrain, 27B seed 1). Same rules as
# watch_rentals.sh: pull adapters/evals/logs when a box reports FINISHED, verify, then release.
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V="/home/ubuntu/.vast-venv/bin/vastai"
declare -A ID=( [st-80bt-loop]=63909381 [st-80bt-ctrl]=63911583 [st-27b-s1]=63909420 )
declare -A DIRS=( [st-80bt-loop]="v3_80bt_loop" [st-80bt-ctrl]="v3_80bt_ctrl" [st-27b-s1]="v3_27b_loop_s1 v3_27b_ctrl_s1" )
sleep 1800
while [ ${#ID[@]} -gt 0 ]; do
  echo "$(date +%m-%d_%H:%M) live=${!ID[*]}"
  for H in "${!ID[@]}"; do
    if timeout 40 ssh $H 'grep -q "SEEDTHINK .* FINISHED" /root/loopedqwen-src/logs/seedthink.out' 2>/dev/null; then
      mkdir -p logs/remote/$H
      rsync -az --ignore-existing --min-size=1 --include='*/' --include='s1b/ckpt_600.*' --include='eval/***' --include='logit/***' --exclude='*' $H:/root/loopedqwen-src/runs/ runs/ 2>/dev/null
      rsync -az $H:/root/loopedqwen-src/logs/ logs/remote/$H/ 2>/dev/null
      n=0; want=0; for d in ${DIRS[$H]}; do want=$((want+2)); n=$((n+$(ls runs/$d/eval/*_think_T2.summary.json 2>/dev/null | wc -l))); done
      echo "  $H finished; local think summaries: $n/$want"
      timeout 40 ssh $H 'grep -E "ARM|FAILED" /root/loopedqwen-src/logs/seedthink.out'
      if [ "$n" -eq "$want" ] && [ -s logs/remote/$H/seedthink.out ]; then
        $V destroy instance ${ID[$H]} -y --api-key "$VAST_AI_API_KEY" 2>&1 | tail -1; unset ID[$H]
      else echo "  $H NOT released: incomplete, needs a look"; fi
    fi
  done
  [ ${#ID[@]} -gt 0 ] && sleep 1200
done
echo "WATCH2 FINISHED"
