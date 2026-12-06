#!/bin/bash
# Install the patched serving model (identical to upstream unless VLLM_LOOPED_GLM=1).
D=$(python3 -c "import vllm_looped_qwen38,os;print(os.path.dirname(vllm_looped_qwen38.__file__))" 2>/dev/null | tail -1)
[ -f $D/modeling_looped_qwen4_exp.py.orig ] || cp $D/modeling_looped_qwen4_exp.py $D/modeling_looped_qwen4_exp.py.orig
cp /root/lq/q4/modeling_looped_qwen4_exp_q4.py $D/modeling_looped_qwen4_exp.py && echo "patched plugin installed in $D"
