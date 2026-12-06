"""Box: dump every eval prompt we use (LCB v6 60, AIME 2024/2025 via upstream's loader; math500/gsm8k/mmlupro 150 via benchlib)."""
import json, sys
from pathlib import Path
sys.path.insert(0, "/workspace/loopedqwen/scripts"); sys.path.insert(0, "/workspace/loopedqwen"); sys.path.insert(0, "/root/lq/q4"); sys.path.insert(0, "/root/lq/tools")
import vllm_eval_q4c as h, benchlib
out = []
suites = h.load_all_v4_suites(Path("/root/bench_cache"), think_cap=28672)
for s in ("livecodebench_v6", "aime_2024", "aime_2025", "math500"):
    for it in suites[s]["items"]:
        out.append({"suite": s, "text": h.build_prompt_v4(s, it)})
for b in ("gsm8k_test", "mmlupro"):
    try:
        for it in benchlib.load_bench(b, 150): out.append({"suite": b, "text": it["prompt"]})
    except Exception as e: print("skip", b, e)
json.dump(out, open("/root/data/eval_items.json", "w"))
import collections; print(collections.Counter(o["suite"] for o in out))
