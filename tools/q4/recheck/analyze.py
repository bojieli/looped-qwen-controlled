"""Tabulate the q4-recheck runs: runs/q4_recheck/<arm>_r<k>/<suite>.jsonl (rows from the patched upstream harness)."""
import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/loopedqwen-src/runs/q4_recheck")
SUITES = ["livecodebench_v6", "aime_2024", "aime_2025"]
ARMS = ["stock_t1", "v41_t3", "v41_t3_cd015", "v41_d1_lora", "v41_t2"]


def load(arm, k, suite):
    p = ROOT / f"{arm}_r{k}" / f"{suite}.jsonl"
    if not p.exists():
        return None
    return {r["question_id"] + f"#{r['i']}": r for r in map(json.loads, p.read_text().splitlines()) if r}


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def mean(x):
    x = list(x)
    return sum(x) / max(1, len(x))


print("== per arm / suite: accuracy per repeat, tokens ==")
for s in SUITES:
    for a in ARMS:
        runs = [(k, load(a, k, s)) for k in range(3)]
        runs = [(k, r) for k, r in runs if r]
        if not runs:
            continue
        accs = [100 * mean(v["passed"] for v in r.values()) for _, r in runs]
        allr = [v for _, r in runs for v in r.values()]
        print(f"{s:18s} {a:13s} n={len(runs[0][1])} acc " + " / ".join(f"{x:.1f}" for x in accs)
              + f" | mean {mean(accs):.1f} range {min(accs):.1f}-{max(accs):.1f}"
              + f" | tok {mean(v['tokens'] for v in allr):.0f} think {mean(v['think_tokens'] for v in allr):.0f}"
              + f" | capped {sum(v['finish'] == 'length' for v in allr)}/{len(allr)}"
              + f" no-answer {sum(bool(v.get('no_answer')) for v in allr)}/{len(allr)}")

print("\n== paired vs stock (same repeat index = same seeds) ==")
for a in ARMS[1:]:
    for s in SUITES + ["ALL"]:
        w = l = 0
        mw = ml = 0
        for ss in (SUITES if s == "ALL" else [s]):
            per_item = {}
            for k in range(3):
                x, y = load(a, k, ss), load("stock_t1", k, ss)
                if not x or not y:
                    continue
                for q in x:
                    if q in y:
                        w += x[q]["passed"] and not y[q]["passed"]
                        l += y[q]["passed"] and not x[q]["passed"]
                        per_item.setdefault(q, []).append((x[q]["passed"], y[q]["passed"]))
            for q, v in per_item.items():
                if len(v) == 3:
                    ma, ms = sum(p for p, _ in v) >= 2, sum(p for _, p in v) >= 2
                    mw += ma and not ms
                    ml += ms and not ma
        if w + l + mw + ml:
            print(f"{a:13s} {s:18s} pooled +{w}/-{l} p={sign_p(w, l):.3f} | majority-of-3 +{mw}/-{ml} p={sign_p(mw, ml):.3f}")

print("\n== noise floor: same arm, different repeats (items whose pass/fail differs) ==")
for a in ARMS[:3]:
    for s in SUITES:
        out = []
        for i in range(3):
            for j in range(i + 1, 3):
                x, y = load(a, i, s), load(a, j, s)
                if x and y:
                    out.append(sum(x[q]["passed"] != y[q]["passed"] for q in x if q in y))
        if out:
            print(f"{a:13s} {s:18s} disagreements per pair of repeats: {out} of {len(load(a, 0, s))}")
