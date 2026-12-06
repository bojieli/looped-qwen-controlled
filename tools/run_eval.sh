#!/bin/bash
# usage: run_eval.sh <model_dir> <checkpoint|none> <passes e.g. 1 or 2,3> <out_dir> [quick]
cd /home/ubuntu/loopedqwen-src
M=$1; C=$2; P=$3; O=$4; Q=${5:-full}
CK=""; [ "$C" != "none" ] && CK="--checkpoint $C"
if [ "$Q" = quick ]; then
  B="gsm8k_test:500:bare,math500:500:bare,mmlupro:500:bare"
else
  B="gsm8k_test:500:bare,math500:500:bare,mmlupro:500:bare,math500:200:direct,humaneval:164:direct,lc_test:150:direct,mmlupro:200:direct,gsm8k_test:150:think,math500:150:think"
fi
.venv/bin/python -u tools/eval_suite.py --model $M $CK --passes $P --benches $B --out $O --batch-size 32 --think-max-tokens 8192 --direct-max-tokens 2048 2>&1 | grep -v -i warn
