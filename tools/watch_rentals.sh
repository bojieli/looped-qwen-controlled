#!/bin/bash
# Overnight watcher for the seed-replication rentals. Every 20 min: when a box reports
# FINISHED, pull adapters + eval outputs + logs, verify the think summaries landed locally, and
# only then release the box. Credit guard: below $5, pull whatever exists and release everything
# so nothing is lost to a forced stop. Never pulls a live jsonl (see tools/pull_runs.sh).
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V="/home/ubuntu/.vast-venv/bin/vastai"
declare -A ID=( [st-30b-s1]=63891040 [st-30b-s2]=63891054 [st-27b-s2]=63891083 [st-9b-s1]=63891093 [st-9b-s2]=63891111 )
pull() { local H=$1
  mkdir -p logs/remote/$H
  rsync -az --ignore-existing --min-size=1 --include='*/' --include='s1b/ckpt_600.*' --include='eval/***' --include='logit/***' --exclude='*' \
    $H:/root/loopedqwen-src/runs/ runs/ 2>/dev/null
  rsync -az $H:/root/loopedqwen-src/logs/ logs/remote/$H/ 2>/dev/null
}
credit() { $V show user --raw --api-key "$VAST_AI_API_KEY" 2>/dev/null | python3 -c "import sys,json; print(int(json.load(sys.stdin).get('credit',0)))"; }
while [ ${#ID[@]} -gt 0 ]; do
  C=$(credit); echo "$(date +%m-%d_%H:%M) credit=\$$C live=${!ID[*]}"
  for H in "${!ID[@]}"; do
    if timeout 40 ssh $H 'grep -q "SEEDTHINK .* FINISHED" /root/loopedqwen-src/logs/seedthink.out' 2>/dev/null; then
      pull $H; T=${H#st-}; M=${T%-s*}; S=${T#*-s}
      n=$(ls runs/v3_${M}_loop_s$S/eval/*_think_T2.summary.json runs/v3_${M}_ctrl_s$S/eval/*_think_T2.summary.json 2>/dev/null | wc -l)
      echo "  $H finished; local think summaries: $n/4"
      timeout 40 ssh $H 'grep -E "ARM|FAILED" /root/loopedqwen-src/logs/seedthink.out'
      if [ "$n" -eq 4 ] || timeout 40 ssh $H 'grep -q "TRAIN FAILED" /root/loopedqwen-src/logs/seedthink.out'; then
        $V destroy instance ${ID[$H]} -y --api-key "$VAST_AI_API_KEY" 2>&1 | tail -1; unset ID[$H]
      fi
    fi
  done
  if [ -n "$C" ] && [ "$C" -lt 5 ]; then
    echo "  CREDIT LOW: pulling everything and releasing"
    for H in "${!ID[@]}"; do pull $H; $V destroy instance ${ID[$H]} -y --api-key "$VAST_AI_API_KEY" 2>&1 | tail -1; unset ID[$H]; done
  fi
  [ ${#ID[@]} -gt 0 ] && sleep 1200
done
echo "WATCH FINISHED: all rentals released"
