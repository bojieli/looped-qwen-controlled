#!/bin/bash
# Watcher for the GLM-gate boxes: pull adapter + eval_budget on FINISHED, verify, release.
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V="/home/ubuntu/.vast-venv/bin/vastai"
declare -A ID=( [glm-a3b-s0]=64159068 [glm-a3b-s1]=64159066 [glm-30b-s0]=64159065 [glm-30b-s1]=64159067 )
declare -A DIR=( [glm-a3b-s0]=v3_a3b_glm [glm-a3b-s1]=v3_a3b_glm_s1 [glm-30b-s0]=v3_30b_glm [glm-30b-s1]=v3_30b_glm_s1 )
declare -A NEED=( [glm-a3b-s0]=3 [glm-a3b-s1]=3 [glm-30b-s0]=2 [glm-30b-s1]=2 )
while [ ${#ID[@]} -gt 0 ]; do
  echo "$(date +%m-%d_%H:%M) live=${!ID[*]}"
  for H in "${!ID[@]}"; do
    if timeout 40 ssh $H "grep -q '^GLM .* FINISHED' /root/loopedqwen-src/logs/glm.out" 2>/dev/null; then
      mkdir -p logs/remote/$H
      rsync -az --ignore-existing --min-size=1 --include='*/' --include='s1b/ckpt_600.*' --include='eval_budget/***' --exclude='*' $H:/root/loopedqwen-src/runs/ runs/ 2>/dev/null
      rsync -az $H:/root/loopedqwen-src/logs/ logs/remote/$H/ 2>/dev/null
      n=$(ls runs/${DIR[$H]}/eval_budget/*_think_T2.summary.json 2>/dev/null | wc -l)
      echo "  $H finished; local think summaries: $n/${NEED[$H]}"
      if [ "$n" -ge "${NEED[$H]}" ] && [ -s runs/${DIR[$H]}/s1b/ckpt_600.safetensors ]; then
        $V destroy instance ${ID[$H]} -y --api-key "$VAST_AI_API_KEY" 2>&1 | tail -1; unset ID[$H]
      else echo "  $H NOT released: incomplete, needs a look"; fi
    fi
  done
  [ ${#ID[@]} -gt 0 ] && sleep 900
done
echo "WATCH7 FINISHED"
