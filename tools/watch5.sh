#!/bin/bash
# Watcher for the gpt-oss-20b and Qwen3.5-35B boxes: pull adapters + eval_budget when the box
# script prints FINISHED, verify the two summaries, release.
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V="/home/ubuntu/.vast-venv/bin/vastai"
declare -A ID=( [go-loop2]=64033202 [go-ctrl]=64028232 [q35-loop]=64033208 [q35-ctrl]=64033211 [q35-loop-s1]=64033220 [q35-ctrl-s1]=64033226 )
declare -A DIR=( [go-loop2]=v3_gptoss_loop [go-ctrl]=v3_gptoss_ctrl [q35-loop]=v3_a35_loop [q35-ctrl]=v3_a35_ctrl [q35-loop-s1]=v3_a35_loop_s1 [q35-ctrl-s1]=v3_a35_ctrl_s1 )
declare -A OUT=( [go-loop2]=gptoss.out [go-ctrl]=gptoss.out [q35-loop]=a35.out [q35-ctrl]=a35.out [q35-loop-s1]=a35.out [q35-ctrl-s1]=a35.out )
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
echo "WATCH5 FINISHED"
