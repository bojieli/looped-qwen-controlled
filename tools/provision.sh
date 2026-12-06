#!/bin/bash
# Provision a rented CUDA box for MLX training/eval. Captures the recipe worked out the hard
# way on the first two boxes:
#   - pip must be upgraded first, or resolving mlx[cuda12] hangs on Ubuntu 22.04's old pip
#   - the nvidia-*-cu12 wheel versions must match the set mlx 0.32.5 was built against
#   - the CUDA devel image ships its own libcublas in /usr/local/cuda/lib64, which shadows the
#     pip 12.9 one; cusolver 11.7.5 then fails with "undefined symbol: cublasSetEnvironmentMode".
#     env.sh puts the wheel libs first, and every job must source it.
set -x
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip rsync git curl >/dev/null
mkdir -p /root/loopedqwen-src/{logs,models,data_gen,runs,data_ext,loopedqwen/data}
cd /root/loopedqwen-src
python3 -m venv .venv
./.venv/bin/pip install -q --upgrade pip setuptools wheel
./.venv/bin/pip install -q "mlx[cuda12]==0.32.5" "mlx-lm==0.31.3" huggingface_hub pyarrow
./.venv/bin/pip install -q \
  "nvidia-cublas-cu12==12.9.3.13" "nvidia-cuda-nvrtc-cu12==12.9.86" \
  "nvidia-cudnn-cu12==9.28.1.4" "nvidia-cufft-cu12==11.4.1.4" \
  "nvidia-cusolver-cu12==11.7.5.82" "nvidia-cusparse-cu12==12.5.10.65" \
  "nvidia-nccl-cu12==2.32.6" "nvidia-nvjitlink-cu12==12.9.86"

cat > /root/loopedqwen-src/env.sh <<'EOF'
cd /root/loopedqwen-src
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=$(ls -d /root/loopedqwen-src/.venv/lib/python3.10/site-packages/nvidia/*/lib 2>/dev/null | tr "\n" ":")
EOF

source /root/loopedqwen-src/env.sh
./.venv/bin/python -c "
import mlx.core as mx
a = mx.ones((512, 512))
print('MLX OK', float((a @ a).sum()), mx.default_device())"
