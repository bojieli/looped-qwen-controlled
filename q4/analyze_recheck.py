#!/usr/bin/env python3
"""LiveCodeBench v6 (60) + AIME 2024/2025 (upstream harness, one repeat): per-arm table and paired sign tests."""
import json
from math import comb
from pathlib import Path
from statistics import median
R = Path("/home/ubuntu/loopedqwen-src/runs/q4_recheck_train")
S = ["livecodebench_v6", "aime_2024", "aime_2025"]
ARMS = ["stock", "ctrl_s0", "ctrl_s1", "ctrl240_s0", "ctrl240_s1", "oc_s0", "oc_s1", "glm_s0", "glm_s1", "old_s0", "old_s1", "ocB_s0", "ocB_s1"]
def load(a, s):
    p = R / f"{s}_{a}.jsonl"
    return {f"{r['question_id']}#{r['i']}": r for r in map(json.loads, p.read_text().splitlines()) if r} if p.exists() else {}
def sp(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)
print("| arm | suite | n | acc | mean think | median think | no-answer | capped |\n|---|---|---|---|---|---|---|---|")
for a in ARMS:
    for s in S:
        v = list(load(a, s).values())
        if v:
            print(f"| {a} | {s} | {len(v)} | {100*sum(r['passed'] for r in v)/len(v):.1f} | {sum(r['think_tokens'] for r in v)/len(v):.0f} | "
                  f"{median(r['think_tokens'] for r in v):.0f} | {sum(bool(r['no_answer']) for r in v)} | {sum(r['finish']=='length' for r in v)} |")
print("\n| arm | vs | acc W/L (3 suites pooled) | p | fewer/more think | p |\n|---|---|---|---|---|---|")
for a in ARMS[1:]:
    seed = a.split("_s")[-1]
    refs = ["stock"] + ([] if a.startswith("ctrl") else [("ctrl240_s" if a.startswith(("old", "ocB")) else "ctrl_s") + seed])
    for ref in refs:
        w = l = tw = tl = 0
        for s in S:
            A, B = load(a, s), load(ref, s)
            for i in A:
                if i in B:
                    w += A[i]["passed"] and not B[i]["passed"]; l += B[i]["passed"] and not A[i]["passed"]
                    tw += A[i]["think_tokens"] < B[i]["think_tokens"]; tl += A[i]["think_tokens"] > B[i]["think_tokens"]
        print(f"| {a} | {ref} | {w}/{l} | {sp(w,l):.3f} | {tw}/{tl} | {sp(tw,tl):.2g} |")
