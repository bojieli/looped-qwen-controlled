#!/bin/bash
# usage: pull_runs.sh <host> <remote-rel-path> <local-rel-path>
#
# Pull evaluation outputs from a rented box WITHOUT clobbering files a local job is writing.
#
# Why this exists: a plain `rsync -az host:runs/e27/theirs/ runs/e27/theirs/` once pulled the
# remote's empty placeholder over a local jsonl that an eval was actively appending to,
# truncating it to zero and destroying 1.5h of per-item results (the summary survived only
# because eval_suite computes it from memory). Two guards:
#   --ignore-existing   never touch a path that already exists locally
#   --min-size=1        never copy an empty remote placeholder
# Merging partial results from both sides is intentionally NOT done here: eval_suite resumes
# from whatever rows exist, so the safe move is to let one box own a given output file.
set -e
H=$1; R=$2; L=$3
[ -n "$H" ] && [ -n "$R" ] && [ -n "$L" ] || { echo "usage: pull_runs.sh <host> <remote> <local>" >&2; exit 2; }
mkdir -p "$L"
rsync -az --ignore-existing --min-size=1 "$H:$R/" "$L/"
echo "pulled $H:$R -> $L (existing local files left untouched)"
