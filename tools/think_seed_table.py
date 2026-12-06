"""Per-seed thinking-token table, loop vs control, paired over identical items.
usage: think_seed_table.py [a3b|30b|9b|27b|80bt ...]   (default: all)"""
import json, sys
from math import comb
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "runs"
# seed-0 files live in model-specific places; seeds >=1 are uniform (v3_<m>_<arm>_s<k>/eval)
SEED0 = {
 "a3b": {"gsm8k_test": ("v3_a3b_loop/eval", "v3_a3b_ctrl/eval"), "math500": ("v3_a3b_loop/eval", "v3_a3b_ctrl/eval")},
 "30b": {"gsm8k_test": ("v3_30b_loop/eval", "v3_30b_ctrl/eval"), "math500": ("v3_30b_loop/eval", "v3_30b_ctrl/eval")},
 "9b":  {"gsm8k_test": ("v3_9b_loop/eval_s1b", "v3_9b_ctrl/eval_s1b"), "math500": ("v3_9b_loop/eval_16k", "v3_9b_ctrl/eval_16k")},
 "27b": {"math500": ("e27/ours_loop", "e27/ours_ctrl"), "mmlupro": ("e27/ours_loop", "e27/ours_ctrl")},
 "80bt": {"gsm8k_test": ("v3_80bt_loop/eval", "v3_80bt_ctrl/eval"), "math500": ("v3_80bt_loop/eval", "v3_80bt_ctrl/eval")},
}
def load(d, b):
    p = R / d / f"{b}_think_T2.jsonl"
    return {json.loads(l)["id"]: json.loads(l) for l in p.open()} if p.exists() else None
def sign(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(w, l) + 1)) / 2**n)
for m in (sys.argv[1:] or list(SEED0)):
    for b, (l0, c0) in SEED0[m].items():
        print(f"\n{m} {b}  (think, 16k cap)")
        print("seed  n   loop_think ctrl_think  ratio   loop_tot ctrl_tot | loop_acc ctrl_acc  fewer/more(loop) p_tok | acc W/L p")
        for s in range(5):
            L, C = (load(l0, b), load(c0, b)) if s == 0 else (load(f"v3_{m}_loop_s{s}/eval", b), load(f"v3_{m}_ctrl_s{s}/eval", b))
            if not L or not C:
                if L or C: print(f"  {s}   one arm only so far")
                continue
            ids = sorted(set(L) & set(C)); n = len(ids)
            mean = lambda D, k: sum(D[i][k] for i in ids) / n
            fw = sum(L[i]["think_tokens"] < C[i]["think_tokens"] for i in ids)
            mo = sum(L[i]["think_tokens"] > C[i]["think_tokens"] for i in ids)
            aw = sum(L[i]["ok"] and not C[i]["ok"] for i in ids); al = sum(C[i]["ok"] and not L[i]["ok"] for i in ids)
            lt, ct = mean(L, "think_tokens"), mean(C, "think_tokens")
            print(f"  {s}  {n:3d}  {lt:9.0f} {ct:10.0f}  {lt/ct-1:+6.1%}  {mean(L,'tokens'):8.0f} {mean(C,'tokens'):8.0f} |"
                  f"  {mean(L,'ok'):6.1%}  {mean(C,'ok'):6.1%}   {fw}/{mo}  p={sign(fw,mo):.2g} | {aw}/{al} p={sign(aw,al):.3f}")
