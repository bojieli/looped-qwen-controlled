#!/bin/bash
# Pull every evaluation output and trained adapter off the rented boxes to this one, so the
# rentals can be released without losing anything.
#
# Uses tools/pull_runs.sh (--ignore-existing --min-size=1) rather than a plain rsync: a plain
# directory sync once pulled a remote empty placeholder over a local jsonl that a local job was
# still appending to, truncating 1.5h of per-item results.
set -u
cd /home/ubuntu/loopedqwen-src

# host : remote run dir : local run dir
PULLS="
loopq2:runs/v3_30b_loop/eval:runs/v3_30b_loop/eval
loopq2:runs/e27/theirs:runs/e27/theirs_a100
loopq3:runs/v3_a3b_loop_s1/eval:runs/v3_a3b_loop_s1/eval
loopq4:runs/v3_a3b_ctrl_s1/eval:runs/v3_a3b_ctrl_s1/eval
"
for spec in $PULLS; do
  H=${spec%%:*}; rest=${spec#*:}; R=${rest%%:*}; L=${rest#*:}
  timeout 600 tools/pull_runs.sh "$H" "/root/loopedqwen-src/$R" "$L" 2>/dev/null \
    || echo "  (skip $H:$R)"
done

# trained adapters that exist only on a rental
for spec in "loopq2:runs/v3_30b_loop/s1b" "loopq3:runs/v3_a3b_loop_s1/s1b" "loopq4:runs/v3_a3b_ctrl_s1/s1b"; do
  H=${spec%%:*}; R=${spec#*:}
  mkdir -p "$R"
  timeout 900 rsync -az --ignore-existing --min-size=1 \
    "$H:/root/loopedqwen-src/$R/ckpt_600.safetensors" "$H:/root/loopedqwen-src/$R/ckpt_600.json" \
    "$R/" 2>/dev/null && echo "adapter $H:$R -> $R" || echo "  (skip adapter $H:$R)"
done

# training logs, for the record
mkdir -p logs/remote
for H in loopq2 loopq3 loopq4 loopq-vast; do
  timeout 300 rsync -az --ignore-existing "$H:/root/loopedqwen-src/logs/" "logs/remote/$H/" 2>/dev/null \
    && echo "logs $H -> logs/remote/$H" || echo "  (skip logs $H)"
done

echo
echo "local adapters now present:"
ls -1 runs/*/s1b/ckpt_600.safetensors runs/*/rlvr/ckpt_final.safetensors 2>/dev/null | sed 's/^/  /'
