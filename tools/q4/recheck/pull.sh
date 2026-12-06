#!/bin/bash
# usage: pull.sh <remote dir name: recheck|recheck_budget> <local runs dir name>
cd /home/ubuntu/loopedqwen-src
mkdir -p runs/_q4raw/$1; rsync -az --exclude _bench_cache q4-recheck:/root/$1/ runs/_q4raw/$1/ 2>/dev/null
for d in runs/_q4raw/$1/r*; do k=${d##*/r}; for f in $d/*.jsonl $d/*.summary.json; do [ -f $f ] || continue; b=$(basename $f)
  for s in livecodebench_v6 aime_2024 aime_2025; do case $b in $s_*) ;; esac; [[ $b == ${s}_* ]] || continue; rest=${b#${s}_}; arm=${rest%%.*}; ext=${rest#*.}
    mkdir -p runs/$2/${arm}_r$k; cp $f runs/$2/${arm}_r$k/$s.$ext; done; done; done
mkdir -p runs/$2/logs; rsync -az q4-recheck:/root/logs/ runs/$2/logs/ 2>/dev/null
