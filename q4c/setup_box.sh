#!/bin/bash
# Environment for a q4-train box (image vllm/vllm-openai:qwen4; its system python already has vLLM with qwen4).
# Mirrors upstream Stage 0 minus the /opt/vllm OCI overlay (not needed inside the official image) and minus HF sync.
set -ex
mkdir -p /workspace /root/logs /root/data
cd /workspace
[ -d loopedqwen ] || git clone -q https://github.com/jasontitus/loopedqwen.git
[ -d loopedqwen-next ] || git clone -q https://github.com/jasontitus/loopedqwen-next.git
git -C loopedqwen checkout -q 33bc0dacf2509f761767db10661c7701b78a5907
git -C loopedqwen-next checkout -q 8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe
pip install -q --no-warn-script-location --root-user-action=ignore pyarrow hf_transfer
uv pip install --system --no-deps einops fla-core==0.6.1 flash-linear-attention==0.6.1
uv pip install --system --no-deps /workspace/loopedqwen/vllm_looped_qwen38
HF_HUB_ENABLE_HF_TRANSFER=1 hf download Qwen/Qwen4-35B-A3B-FP8 --revision 4d35041fcd017a5608bd83bb65388757919d029c > /root/logs/dl.log 2>&1
ln -sfn /root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c /root/model
echo SETUP DONE
