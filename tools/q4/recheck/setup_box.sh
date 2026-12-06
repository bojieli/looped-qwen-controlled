#!/bin/bash
# q4-recheck box setup (image vllm/vllm-openai:qwen4). Same pins as the sibling q4-train setup; no HF uploads.
set -ex
mkdir -p /workspace /root/logs /root/q4loop
cd /workspace
[ -d loopedqwen ] || git clone -q https://github.com/jasontitus/loopedqwen.git
git -C loopedqwen checkout -q 33bc0dacf2509f761767db10661c7701b78a5907
pip install -q --no-warn-script-location --root-user-action=ignore pyarrow hf_transfer
uv pip install --system --no-deps einops fla-core==0.6.1 flash-linear-attention==0.6.1
uv pip install --system --no-deps /workspace/loopedqwen/vllm_looped_qwen38
HF_HUB_ENABLE_HF_TRANSFER=1 hf download sliderforthewin/Looped-Qwen4-35B-A3B --local-dir /root/q4loop > /root/logs/dl_adapter.log 2>&1
HF_HUB_ENABLE_HF_TRANSFER=1 hf download Qwen/Qwen4-35B-A3B-FP8 --revision 4d35041fcd017a5608bd83bb65388757919d029c > /root/logs/dl.log 2>&1
echo SETUP DONE
