#!/bin/bash
# usage: rent.sh <offer> <label>   -- creates a q4c-* instance (image vllm/vllm-openai:qwen4), adds an ssh alias
cd /home/ubuntu/loopedqwen-src
source <(grep -m1 "VAST_AI_API_KEY" ~/.bashrc) 2>/dev/null
V=/home/ubuntu/.vast-venv/bin/vastai; OFFER=$1; L=$2
case $L in q4c-*) ;; *) echo "label must be q4c-*"; exit 1;; esac
ID=$($V create instance $OFFER --image vllm/vllm-openai:qwen4 --disk 230 --ssh --label $L --raw --api-key "$VAST_AI_API_KEY" | .venv/bin/python -c "import json,sys; print(json.load(sys.stdin)['new_contract'])")
[ -n "$ID" ] || { echo "$L CREATE FAILED"; exit 1; }
echo "$L id=$ID"
$V attach ssh $ID "$(cat ~/.ssh/vast_loopq.pub)" --api-key "$VAST_AI_API_KEY" >/dev/null 2>&1
for i in $(seq 60); do
  read H P S <<< "$($V show instance $ID --raw --api-key "$VAST_AI_API_KEY" | .venv/bin/python -c "
import json,sys
i=json.load(sys.stdin); print(i.get('ssh_host') or '-', i.get('ssh_port') or '-', i.get('actual_status') or '-')")"
  [ "$S" = running ] && [ "$H" != - ] && break; sleep 20
done
sed -i "/^Host $L\$/,/^\$/d" ~/.ssh/config
printf "Host %s\n  HostName %s\n  Port %s\n  User root\n  IdentityFile ~/.ssh/vast_loopq\n  StrictHostKeyChecking no\n  UserKnownHostsFile /dev/null\n\n" $L $H $P >> ~/.ssh/config
echo "$L id=$ID ssh=$H:$P status=$S"
