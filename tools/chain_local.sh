#!/bin/bash
# Local card priority order:
#   1. A3B thinking comparison  (MoE headline: stock vs loop vs control)
#   2. 27B recurrent arm        (27B headline; moved here because the Max-Q managed only
#                                49 s/step vs ~12 s/step on the A100 and ~8 s/step here)
#   3. A3B non-thinking + answer-only probe (secondary; eval_suite resumes, so re-running
#                                ev_a3b.sh later skips everything already done)
cd /home/ubuntu/loopedqwen-src

# 1. wait for the last of the three thinking runs
until [ -f runs/v3_a3b_ctrl/eval/math500_think_T2.summary.json ]; do
  pgrep -f "tools/ev_a3b.sh" >/dev/null || { echo "ev_a3b.sh gone before thinking runs finished" >&2; break; }
  sleep 120
done

# stop the secondary phases for now; they resume in step 3
for p in $(pgrep -f "tools/ev_a3b.sh"); do
  ps -o cmd= -p "$p" | grep -q ev_a3b && kill "$p"
done
sleep 10
for p in $(pgrep -f "eval_suite.py --model models/Qwen3.6-35B-A3B"); do
  ps -o cmd= -p "$p" | grep -q eval_suite && kill "$p"
done
sleep 15

# 2. the 27B recurrent arm, with the published adapter's geometry
tools/v3_stage.sh 27b loop 70 > logs/stage_27b_loop_local.out 2>&1

# 3. back to the remaining A3B modes
tools/ev_a3b.sh
