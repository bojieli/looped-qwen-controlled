#!/bin/bash
# Watcher for the thinking-budget re-score boxes: pull eval_budget on FINISHED, verify, release.
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V="/home/ubuntu/.vast-venv/bin/vastai"
declare -A ID=( [rs-a1]=64024266 [rs-a2]=64024269 [rs-b1]=64024272 [rs-b2]=64024273 )
declare -A RUNS=( [rs-a1]="v3_a3b_loop v3_a3b_ctrl v3_a3b_loop_s1" [rs-a2]="v3_a3b_ctrl_s1 v3_a3b_loop_s2 v3_a3b_ctrl_s2" [rs-b1]="v3_30b_loop v3_30b_ctrl v3_30b_loop_s1" [rs-b2]="v3_30b_ctrl_s1 v3_30b_loop_s2 v3_30b_ctrl_s2" )
while [ ${#ID[@]} -gt 0 ]; do
  echo "$(date +%m-%d_%H:%M) live=${!ID[*]}"
  for H in "${!ID[@]}"; do
    if timeout 40 ssh $H 'grep -q "^BUDGET BOX FINISHED" /root/loopedqwen-src/logs/budget.out' 2>/dev/null; then
      mkdir -p logs/remote/$H
      rsync -az --ignore-existing --min-size=1 --include='*/' --include='eval_budget/math500*' --exclude='*' $H:/root/loopedqwen-src/runs/ runs/ 2>/dev/null
      rsync -az $H:/root/loopedqwen-src/logs/ logs/remote/$H/ 2>/dev/null
      ok=1; for r in ${RUNS[$H]}; do [ -s runs/$r/eval_budget/math500_think_T2.summary.json ] || ok=0; done
      if [ $ok -eq 1 ]; then echo "  $H complete"; $V destroy instance ${ID[$H]} -y --api-key "$VAST_AI_API_KEY" 2>&1 | tail -1; unset ID[$H]
      else echo "  $H NOT released: incomplete, needs a look"; fi
    fi
  done
  [ ${#ID[@]} -gt 0 ] && sleep 600
done
echo "WATCH4 FINISHED"
