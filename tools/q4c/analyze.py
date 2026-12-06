"""Concise-trace experiment on Qwen4: per-arm tables and paired comparisons. usage: python -I tools/q4c/analyze.py"""
import json, glob, os, statistics as st, collections
from math import comb
R = "runs/q4c_eval"; SUITES = ("math500", "aime_2024", "aime_2025", "livecodebench_v6")
def load(k, s, t):
    p = f"{R}/r{k}/{s}_{t}.jsonl"
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None
def sign(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)
tags = sorted({os.path.basename(p)[len(s_) + 1:-6] for s_ in SUITES for p in glob.glob(f"{R}/r0/{s_}_*.jsonl")})
print("arm | suite | acc per repeat | mean acc | mean/median think | forced | capped")
for t in tags:
    for s in SUITES:
        reps = [load(k, s, t) for k in (0, 1, 2)]; reps = [r for r in reps if r]
        if not reps: continue
        acc = [round(100 * sum(x["passed"] for x in r) / len(r), 1) for r in reps]
        th = [x["think_tokens"] for r in reps for x in r]
        print(f"{t:10s} {s:17s} {acc} {st.mean(acc):.1f} | {st.mean(th):.0f}/{st.median(th):.0f} | "
              f"{sum(x.get('budget_forced', False) for r in reps for x in r)} | {sum(x['finish'] != 'stop' for r in reps for x in r)}")
def cmp(a, b):
    out = []
    for s in SUITES:
        w = l = sh = lo = 0; ta = tb = 0; n = 0
        for k in (0, 1, 2):
            ra, rb = load(k, s, a), load(k, s, b)
            if not ra or not rb: continue
            for x, y in zip(ra, rb):
                n += 1; w += x["passed"] and not y["passed"]; l += y["passed"] and not x["passed"]
                sh += x["think_tokens"] < y["think_tokens"]; lo += x["think_tokens"] > y["think_tokens"]
                ta += x["think_tokens"]; tb += y["think_tokens"]
        if n: out.append(f"{s}: acc W/L {w}/{l} p={sign(w, l):.2f}; think {100 * (ta / tb - 1):+.0f}% shorter/longer {sh}/{lo} p={sign(sh, lo):.1e}")
    return " || ".join(out)
print("\npaired comparisons (pooled over available repeats)")
for t in tags:
    if t.startswith(("stock",)): 
        if t == "stocklow" and "stock" in tags: print("stocklow vs stock ::", cmp("stocklow", "stock"))
        continue
    arm, seed = t.rsplit("_", 1)
    if arm != "ctrl" and f"ctrl_{seed}" in tags: print(t, "vs", f"ctrl_{seed}", "::", cmp(t, f"ctrl_{seed}"))
    for b in ("stock", "stocklow"):
        if b in tags: print(t, "vs", b, "::", cmp(t, b))
