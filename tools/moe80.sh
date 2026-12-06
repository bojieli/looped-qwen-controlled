#!/bin/bash
# usage: moe80.sh <loop|ctrl> [mem-gb]
#
# Qwen3-Next-80B-A3B-Thinking, the third MoE: 3B active of 80B = 3.8% active, vs
# Qwen3.6-35B-A3B's 8.6% and Qwen3-30B-A3B's 10%. Architecture is `qwen3_next` -- exactly the
# class looped_qwen38.py's MoE patch already targets, and it has the `is_linear` hybrid
# attention the code was written for, so no architecture work.
#
# 4-bit, because 8-bit is 80GB of weights alone. That is a confound for cross-model absolute
# numbers but not for the loop-vs-control contrast, which is what the experiment is about:
# both arms share the identical quantized base.
#
# This box runs ONE arm. The paired arm runs on the other new box from the same data, which the
# relay md5-verifies.
set -x
ARM=$1; MEM=${2:-62}
cd /root/loopedqwen-src
# env.sh is written by provision.sh, which may still be running: re-source each attempt
until [ -f /root/loopedqwen-src/env.sh ] && source /root/loopedqwen-src/env.sh && \
      ./.venv/bin/python -c "import mlx.core" 2>/dev/null; do sleep 30; done   # wait for provisioning

[ -f models/Qwen3-Next-80B-A3B-Thinking-4bit/config.json ] || ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('mlx-community/Qwen3-Next-80B-A3B-Thinking-4bit',
                  local_dir='models/Qwen3-Next-80B-A3B-Thinking-4bit')
print('80B DONE')" > logs/dl_80b.log 2>&1

# 4-bit MoE training is the one untested piece: check a few steps before committing hours.
if [ ! -f logs/smoke80.ok ]; then
  ./.venv/bin/python -u - <<'PY' > logs/smoke80.log 2>&1
import sys; sys.path.insert(0, "loopedqwen")
import mlx.core as mx
from mlx_lm import load
from looped_qwen38 import LoopConfig, LoopedQwen38
base, tok = load("models/Qwen3-Next-80B-A3B-Thinking-4bit")
base.eval()
cfg = LoopConfig(core_start=16, core_end=32, num_passes=2, coda_lora_layers=12, lora_rank=16)
m = LoopedQwen38(base, cfg); m.eval()
print("is_moe:", m.is_moe, "layers:", len(m.layers))
out = m(mx.array([tok.encode("2+2=")]))
lg = out[0] if isinstance(out, tuple) else out
print("forward ok", lg.shape, "finite:", bool(mx.isfinite(lg).all()))
PY
  grep -q "finite: True" logs/smoke80.log && touch logs/smoke80.ok
fi
[ -f logs/smoke80.ok ] || { echo "80B SMOKE FAILED -- see logs/smoke80.log" >&2; exit 1; }

until [ -s data_gen/v3_80b/sft_train_4k_curated.jsonl ]; do sleep 120; done
tools/v3_stage.sh 80b $ARM $MEM > logs/stage_80b_$ARM.out 2>&1
