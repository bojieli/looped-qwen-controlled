"""Re-grade bare-mode runs with a lenient parser.

Bare mode caps generation at 48 tokens and asks for \\boxed{}. The brevity-trained adapters
answer with a naked number or letter instead, which the strict grader scores wrong. That is a
format mismatch, not a reasoning failure, so every arm must be graded the same lenient way
before bare-mode accuracies are compared.

  python tools/regrade_bare.py runs/v3_9b_loop/eval_s1b/gsm8k_test_bare_T2.jsonl ...
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from benchlib import last_boxed, load_bench, math_equal  # noqa: E402

NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def lenient(item: dict, text: str) -> bool:
    b = last_boxed(text)
    if b is not None:  # answered in the requested format: grade it strictly
        if item["kind"] == "math":
            return math_equal(b, item["gold"])
        b2 = re.sub(r"\\text\{([^{}]*)\}", r"\1", b).strip().strip(".").strip("()")
        return b2[:1].upper() == item["gold"] and (len(b2) == 1 or not b2[1].isalnum())
    t = text.strip()
    if item["kind"] == "math":
        nums = NUM.findall(t.replace("$", ""))
        return bool(nums) and math_equal(nums[-1], item["gold"])
    m = re.match(r"^[^A-J]*\b([A-J])\b", t)  # a lone option letter, optionally prefixed
    return bool(m) and m.group(1) == item["gold"]


def main(paths):
    print(f"{'file':52s} {'n':>4s} {'strict':>7s} {'lenient':>8s}")
    for p in paths:
        p = Path(p)
        rows = [json.loads(l) for l in p.read_text().split("\n") if l.strip()]
        bench = p.name.split("_bare_")[0]
        by = {it["id"]: it for it in load_bench(bench)}
        ok = [lenient(by[r["id"]], r["text"]) for r in rows if r["id"] in by]
        strict = sum(r["ok"] for r in rows if r["id"] in by)
        n = len(ok)
        print(f"{str(p):52s} {n:4d} {strict/n:7.3f} {sum(ok)/n:8.3f}")
        (p.with_suffix(".lenient.json")).write_text(json.dumps(
            {"n": n, "strict_acc": strict / n, "lenient_acc": sum(ok) / n}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
