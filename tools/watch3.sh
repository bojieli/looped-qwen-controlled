#!/bin/bash
# Watcher for the per-arm boxes (tools/armthink.sh) and for st-27b-s1, whose ctrl arm moved to
# its own box. Pull adapters/evals/logs on FINISHED, verify the two think summaries are local,
# then release. Same pull rules as watch_rentals.sh.
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V="/home/ubuntu/.vast-venv/bin/vastai"
declare -A ID=( [p-27b-ctrl-s1]=63986958 [p-27b-ctrl-s2]=63986963 [p-a3b-loop-s4]=64000530 [p-a3b-ctrl-s4]=63986989 [st-27b-s1]=63909420 )
declare -A DIR=( [p-27b-ctrl-s1]=v3_27b_ctrl_s1 [p-27b-ctrl-s2]=v3_27b_ctrl_s2 [p-a3b-loop-s4]=v3_a3b_loop_s4 [p-a3b-ctrl-s4]=v3_a3b_ctrl_s4 [st-27b-s1]=v3_27b_loop_s1 )
while [ ${#ID[@]} -gt 0 ]; do
  echo "$(date +%m-%d_%H:%M) live=${!ID[*]}"
  for H in "${!ID[@]}"; do
    if timeout 40 ssh $H 'grep -q "^SEEDTHINK .* FINISHED" /root/loopedqwen-src/logs/seedthink.out' 2>/dev/null; then
      mkdir -p logs/remote/$H
      rsync -az --ignore-existing --min-size=1 --include='*/' --include='s1b/ckpt_600.*' --include='eval/***' --include='logit/***' --exclude='*' $H:/root/loopedqwen-src/runs/ runs/ 2>/dev/null
      rsync -az $H:/root/loopedqwen-src/logs/ logs/remote/$H/ 2>/dev/null
      n=$(ls runs/${DIR[$H]}/eval/*_think_T2.summary.json 2>/dev/null | wc -l)
      echo "  $H finished; local think summaries: $n/2"
      if [ "$n" -eq 2 ] && [ -s runs/${DIR[$H]}/s1b/ckpt_600.safetensors ]; then
        $V destroy instance ${ID[$H]} -y --api-key "$VAST_AI_API_KEY" 2>&1 | tail -1; unset ID[$H]
      else echo "  $H NOT released: incomplete, needs a look"; fi
    fi
  done
  [ ${#ID[@]} -gt 0 ] && sleep 900
done
echo "WATCH3 FINISHED"
