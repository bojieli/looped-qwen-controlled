#!/bin/bash
# Watcher for the open-channel (bridges-only) boxes: pull adapter + evals on FINISHED, verify, release.
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V="/home/ubuntu/.vast-venv/bin/vastai"
declare -A ID=( [oc-a3b-s0]=64170283 [oc-a3b-s1]=64170282 [oc-30b-s0]=64170281 [oc-30b-s1]=64170280 )
declare -A DIR=( [oc-a3b-s0]=v4_a3b_oc [oc-a3b-s1]=v4_a3b_oc_s1 [oc-30b-s0]=v4_30b_oc [oc-30b-s1]=v4_30b_oc_s1 )
declare -A NEED=( [oc-a3b-s0]=6 [oc-a3b-s1]=6 [oc-30b-s0]=4 [oc-30b-s1]=4 )
while [ ${#ID[@]} -gt 0 ]; do
  echo "$(date +%m-%d_%H:%M) live=${!ID[*]}"
  for H in "${!ID[@]}"; do
    if timeout 40 ssh $H "grep -q '^OC .* FINISHED' /root/loopedqwen-src/logs/oc.out" 2>/dev/null; then
      mkdir -p logs/remote/$H
      rsync -az --ignore-existing --min-size=1 --include='*/' --include='pa/ckpt_*' --include='eval_budget/***' --exclude='*' $H:/root/loopedqwen-src/runs/ runs/ 2>/dev/null
      rsync -az $H:/root/loopedqwen-src/logs/ logs/remote/$H/ 2>/dev/null
      n=$(ls runs/${DIR[$H]}/eval_budget/*.summary.json 2>/dev/null | wc -l)
      echo "  $H finished; local summaries: $n/${NEED[$H]}"
      if [ "$n" -ge "${NEED[$H]}" ] && [ -s runs/${DIR[$H]}/pa/ckpt_150.safetensors ]; then
        $V destroy instance ${ID[$H]} -y --api-key "$VAST_AI_API_KEY" 2>&1 | tail -1; unset ID[$H]
      else echo "  $H NOT released: incomplete, needs a look"; fi
    fi
  done
  [ ${#ID[@]} -gt 0 ] && sleep 900
done
echo "WATCH8 FINISHED"
