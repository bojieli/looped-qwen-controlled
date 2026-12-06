"""Consolidated loop-vs-control table across every model in the study.

One row per (model, benchmark, mode) with the paired sign test that matters: the looped arm
against its matched no-loop control, trained on identical data for identical steps. Answer-only
is graded leniently for every arm (`tools/regrade_bare.py`) because the brevity-trained adapters
answer with a naked number or letter instead of \\boxed{}.

  python tools/final_table.py
"""
from __future__ import annotations

import json
import os
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from benchlib import load_bench  # noqa: E402
from tools.regrade_bare import lenient  # noqa: E402

# model label -> (loop eval dir, control eval dir, loop T, ctrl T)
MODELS = [
    ("9B dense",        "runs/v3_9b_loop/eval_s1b",   "runs/v3_9b_ctrl/eval_s1b",   2, 2),
    ("27B dense",       "runs/e27/ours_loop",         "runs/e27/ours_ctrl",         2, 2),
    ("A3B MoE",         "runs/v3_a3b_loop/eval",      "runs/v3_a3b_ctrl/eval",      2, 2),
    ("A3B MoE seed1",   "runs/v3_a3b_loop_s1/eval",   "runs/v3_a3b_ctrl_s1/eval",   2, 2),
    ("30B MoE",         "runs/v3_30b_loop/eval",      "runs/v3_30b_ctrl/eval",      2, 2),
]
BENCHES = [
    ("mmlupro", "bare"), ("math500", "bare"), ("gsm8k_test", "bare"),
    ("humaneval", "direct"), ("math500", "direct"), ("mmlupro", "direct"), ("lc_test", "direct"),
    ("gsm8k_test", "think"), ("math500", "think"),
]
LABEL = {"bare": "answer-only", "direct": "non-think", "think": "thinking"}
_cache: dict = {}


def load(d, bench, mode, T):
    p = ROOT / d / f"{bench}_{mode}_T{T}.jsonl"
    if not p.exists():
        return None
    rows = {}
    for line in p.read_text().split("\n"):
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    return rows or None


def correct(rows, i, bench, mode):
    if mode == "bare":
        if bench not in _cache:
            _cache[bench] = {it["id"]: it for it in load_bench(bench)}
        return lenient(_cache[bench][i], rows[i]["text"])
    return bool(rows[i]["ok"])


def sign(a, b):
    n = a + b
    if not n:
        return 1.0
    return min(sum(comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n * 2, 1.0)


def main():
    print("loop vs matched no-loop control, paired sign tests over identical items")
    print("(answer-only graded leniently for every arm)\n")
    print(f"{'model':15s} {'benchmark':11s} {'mode':12s} {'loop':>7s} {'ctrl':>7s} "
          f"{'delta':>7s}  {'wins':>8s}  {'p':>8s}")
    sig_moe = sig_dense = 0
    for label, dl, dc, tl, tc in MODELS:
        any_row = False
        for bench, mode in BENCHES:
            L, C = load(dl, bench, mode, tl), load(dc, bench, mode, tc)
            if not (L and C):
                continue
            ids = sorted(set(L) & set(C))
            if not ids:
                continue
            any_row = True
            la = sum(correct(L, i, bench, mode) for i in ids) / len(ids) * 100
            ca = sum(correct(C, i, bench, mode) for i in ids) / len(ids) * 100
            a = sum(1 for i in ids if correct(L, i, bench, mode) and not correct(C, i, bench, mode))
            b = sum(1 for i in ids if correct(C, i, bench, mode) and not correct(L, i, bench, mode))
            p = sign(a, b)
            star = " *" if p < 0.05 else ""
            print(f"{label:15s} {bench:11s} {LABEL[mode]:12s} {la:6.1f}% {ca:6.1f}% "
                  f"{la-ca:+6.1f}  {a:3d}/{b:3d}  {p:8.4f}{star}")
            if p < 0.05:
                if "MoE" in label:
                    sig_moe += 1 if la > ca else -1
                else:
                    sig_dense += 1 if la > ca else -1
        if not any_row:
            print(f"{label:15s} (no completed benchmarks yet)")
    print(f"\nsignificant results: MoE net {sig_moe:+d}, dense net {sig_dense:+d}"
          "   (+1 per win for recurrence, -1 per loss)")


if __name__ == "__main__":
    main()
