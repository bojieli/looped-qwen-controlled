#!/bin/bash
# local: wait for the box, push pool + gen.py, run a 24-prompt phase 1 and phase 2 smoke test, print stats
BOX=$1; cd /home/ubuntu/loopedqwen-src
until grep -q "BOX READY" runs/q4c_logs/bring_$BOX.log 2>/dev/null; do sleep 20; done
rsync -a -e "ssh -q" q4c/ $BOX:/root/lq/q4/; rsync -a -e "ssh -q" data_gen/q4c/pool.jsonl $BOX:/root/data/pool.jsonl
timeout 3000 ssh -q $BOX 'cd /tmp && rm -f /root/data/smoke_p*.jsonl && python3 -u /root/lq/q4/gen.py --pool /root/data/pool.jsonl --phase 1 --limit 48 --out /root/data/smoke_p1.jsonl > /root/logs/smoke_p1.log 2>&1; tail -n 3 /root/logs/smoke_p1.log | cut -c1-300; python3 -u /root/lq/q4/gen.py --pool /root/data/pool.jsonl --phase 2 --limit 48 --p1 /root/data/smoke_p1.jsonl --out /root/data/smoke_p2.jsonl > /root/logs/smoke_p2.log 2>&1; tail -n 3 /root/logs/smoke_p2.log | cut -c1-300; python3 - <<P
import json,statistics as st
r=[json.loads(l) for l in open("/root/data/smoke_p1.jsonl")]
for s in sorted({x["source"] for x in r}):
    v=[x for x in r if x["source"]==s]; print("P1",s,len(v),"median think",st.median(x["think"] for x in v),"ok",sum(x["ok"] for x in v),"unfinished",sum(x["finish"]!="stop" for x in v),">=1000",sum(x["think"]>=1000 or x["finish"]!="stop" for x in v))
r=[json.loads(l) for l in open("/root/data/smoke_p2.jsonl")]
for x in r:
    xh=sorted(a["think"] if a["finish"]=="stop" else 16384 for a in x["attempts"] if a["effort"]=="xhigh"); lo=[a["think"] for a in x["attempts"] if a["effort"]=="low"]
    b=x["best"]; print("P2",x["source"],"xhigh",xh,"low",lo,"ok",[int(a["ok"]) for a in x["attempts"]],"best",(b["effort"],b["think"]) if b else None,"direct",bool(x["direct"]),x["direct_tried"])
P'
echo SMOKE DONE
