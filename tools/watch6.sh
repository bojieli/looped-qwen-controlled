#!/bin/bash
# Watcher for the gpt-oss-20b and Qwen3.5-35B boxes: pull adapters + eval_budget when the box
# script prints FINISHED, verify the two summaries, release.
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V="/home/ubuntu/.vast-venv/bin/vastai"
declare -A ID=( [q35-loop-s2]=64114040 [q35-loop-s3]=64114041 [q35-ctrl-s3]=64114042 [q35-ctrl-s2]=64134904 )
declare -A DIR=( [q35-loop-s2]=v3_a35_loop_s2 [q35-loop-s3]=v3_a35_loop_s3 [q35-ctrl-s3]=v3_a35_ctrl_s3 [q35-ctrl-s2]=v3_a35_ctrl_s2 )
declare -A OUT=( [q35-loop-s2]=a35.out [q35-loop-s3]=a35.out [q35-ctrl-s3]=a35.out [q35-ctrl-s2]=a35.out )
while [ ${#ID[@]} -gt 0 ]; do
  echo "$(date +%m-%d_%H:%M) live=${!ID[*]}"
  for H in "${!ID[@]}"; do
    if timeout 40 ssh $H "grep -qE '^(GPTOSS|A35) .* FINISHED' /root/loopedqwen-src/logs/${OUT[$H]} && ! pgrep -f "[e]val_suite.py" >/dev/null" 2>/dev/null; then
      mkdir -p logs/remote/$H
      rsync -az --ignore-existing --min-size=1 --include='*/' --include='s1b/ckpt_600.*' --include='eval_budget/***' --exclude='*' $H:/root/loopedqwen-src/runs/ runs/ 2>/dev/null
      rsync -az $H:/root/loopedqwen-src/logs/ logs/remote/$H/ 2>/dev/null
      n=$(ls runs/${DIR[$H]}/eval_budget/*_think_T2.summary.json 2>/dev/null | wc -l)
      echo "  $H finished; local think summaries: $n/2"
      if [ "$n" -eq 2 ] && [ -s runs/${DIR[$H]}/s1b/ckpt_600.safetensors ]; then
        $V destroy instance ${ID[$H]} -y --api-key "$VAST_AI_API_KEY" 2>&1 | tail -1; unset ID[$H]
      else echo "  $H NOT released: incomplete, needs a look"; fi
    fi
  done
  [ ${#ID[@]} -gt 0 ] && sleep 900
done
echo "WATCH6 FINISHED"
