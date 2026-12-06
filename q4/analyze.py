#!/usr/bin/env python3
"""Tables for the Qwen4 arms: per-arm accuracy / thinking tokens / no-answer / capped, and paired sign tests."""
import json, sys
from math import comb
from pathlib import Path

ROOT = Path("/home/ubuntu/loopedqwen-src/runs")
BENCH = ["gsm8k_test", "math500", "mmlupro"]


def load(arm, b):
    p = ROOT / f"q4_{arm}" / "eval" / f"{b}_think.jsonl"
    if not p.exists():
        return None
    rows = {}
    for l in p.read_text().split("\n"):
        if l.strip():
            r = json.loads(l); rows[r["id"]] = r
    return rows


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def noans(r):
    return r["finish"] != "length" and r["text"].startswith("<think>") and "</think>" not in r["text"]


arms = sys.argv[1:] or ["stock_tr", "oc_s0", "oc_s1", "oc_s0_T3", "oc_s1_T3", "glm_s0", "glm_s1", "ctrl_s0", "ctrl_s1",
                        "old_s0", "old_s1", "ocB_s0", "ocB_s1", "ctrl240_s0", "ctrl240_s1"]
from statistics import median
print("| arm | bench | n | acc | mean think tok | median think tok | mean total tok | no-answer | capped |")
print("|---|---|---|---|---|---|---|---|---|")
for a in arms:
    for b in BENCH:
        R = load(a, b)
        if not R:
            continue
        v = list(R.values())
        print(f"| {a} | {b} | {len(v)} | {100*sum(r['ok'] for r in v)/len(v):.1f} | {sum(r['think_tokens'] for r in v)/len(v):.0f} | {median(r['think_tokens'] for r in v):.0f} "
              f"| {sum(r['tokens'] for r in v)/len(v):.0f} | {sum(noans(r) for r in v)} | {sum(r['finish']=='length' for r in v)} |")
print()
print("| arm | vs | bench | acc W/L | sign p | fewer/more think tok | sign p |")
print("|---|---|---|---|---|---|---|")
for a in arms:
    if a.startswith(("stock", "ctrl")):
        continue
    seed = a.split("_s")[-1].split("_")[0] if "_s" in a else "0"
    cref = f"ctrl240_s{seed}" if a.startswith(("old", "ocB")) else f"ctrl_s{seed}"
    for ref in ("stock_tr", cref):
        for b in BENCH:
            A, B = load(a, b), load(ref, b)
            if not A or not B:
                continue
            ids = [i for i in A if i in B]
            w = sum(A[i]["ok"] and not B[i]["ok"] for i in ids); l = sum(B[i]["ok"] and not A[i]["ok"] for i in ids)
            tw = sum(A[i]["think_tokens"] < B[i]["think_tokens"] for i in ids); tl = sum(A[i]["think_tokens"] > B[i]["think_tokens"] for i in ids)
            print(f"| {a} | {ref} | {b} | {w}/{l} | {sign_p(w,l):.3f} | {tw}/{tl} | {sign_p(tw,tl):.2g} |")
