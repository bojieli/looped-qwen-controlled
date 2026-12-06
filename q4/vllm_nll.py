#!/usr/bin/env python3
"""Cross-stack check: teacher-forced held-out NLL of the SERVED model (vLLM prompt_logprobs) on the same
val rows the trainer scores. Should match the trainer's nll_* for the arm being served.

  python3 vllm_nll.py /root/data/qwen4_35b_rows.jsonl [n_rows]
"""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
rows = [r for r in rows if r.get("bucket") == "val"][: int(sys.argv[2]) if len(sys.argv) > 2 else 48]


def one(r):
    ids = r["input_ids"]
    body = {"model": "q4", "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 1}
    req = urllib.request.Request("http://127.0.0.1:8000/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    pl = out["choices"][0]["prompt_logprobs"]
    s = n = 0
    for pos in range(max(1, int(r["prompt_len"])), len(ids)):
        d = pl[pos]
        e = d.get(str(ids[pos]))
        if e is None:
            continue
        s -= e["logprob"]; n += 1
    return s, n


with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(one, rows))
S = sum(a for a, _ in res); N = sum(b for _, b in res)
print(json.dumps({"rows": len(rows), "tokens": N, "nll": S / max(1, N)}))
