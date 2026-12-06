#!/bin/bash
# rent_a35.sh <offer_id> <label> <arm> <seed>: rent one box, register ssh alias, push and launch a35.sh
OFFER=$1; L=$2; ARM=$3; SEED=$4
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V=/home/ubuntu/.vast-venv/bin/vastai
ID=$($V create instance $OFFER --image nvidia/cuda:12.8.1-devel-ubuntu22.04 --disk 160 --ssh --direct --env '-e HF_HOME=/root/hf' --label $L --raw --api-key "$VAST_AI_API_KEY" | .venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
[ -n "$ID" ] || { echo "$L RENT FAILED"; exit 1; }
echo "$L id=$ID"
$V attach ssh $ID "$(cat ~/.ssh/vast_loopq.pub)" --api-key "$VAST_AI_API_KEY" >/dev/null 2>&1
while :; do
  HP=$($V show instance $ID --raw --api-key "$VAST_AI_API_KEY" | .venv/bin/python -c "
import json,sys; i=json.load(sys.stdin)
print(i.get('ssh_host') or '', i.get('ssh_port') or '', i.get('actual_status') or '')")
  set -- $HP; [ "$3" = running ] && [ -n "$1" ] && break; sleep 30
done
printf '\nHost %s\n  HostName %s\n  Port %s\n  User root\n  IdentityFile ~/.ssh/vast_loopq\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n' $L $1 $2 >> ~/.ssh/config
/tmp/claude-1000/-home-ubuntu/f204cd04-b1e1-485a-941a-2dd4dcf77f76/scratchpad/push8.sh $L v3_a3b a35.out tools/a35.sh $ARM $SEED
