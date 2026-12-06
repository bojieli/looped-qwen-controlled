"""Per-arm table + paired sign tests for the Qwen4 arms (runs/q4_<arm>/eval/<bench>_think<suffix>.jsonl)."""
import json, sys
from math import comb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
ARMS = ["stock", "d1", "T2", "T3"]; BENCHES = ["gsm8k_test", "math500", "mmlupro"]

def load(arm, bench, suffix=""):
    p = ROOT / "runs" / f"q4_{arm}" / "eval" / f"{bench}_think{suffix}.jsonl"
    if not p.exists(): return None
    d = {}
    for l in p.read_text().split("\n"):
        if l.strip():
            r = json.loads(l); d[r["id"]] = r
    return d

def sign_p(w, l):
    n = w + l
    if n == 0: return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)

def stats(d):
    rows = list(d.values()); n = len(rows)
    noans = sum(r["finish"] != "length" and r["text"].startswith("<think>") and "</think>" not in r["text"] for r in rows)
    return dict(n=n, acc=100 * sum(r["ok"] for r in rows) / n, think=sum(r["think_tokens"] for r in rows) / n,
                tok=sum(r["tokens"] for r in rows) / n, noans=noans, cap=sum(r["finish"] == "length" for r in rows))

suffixes = sys.argv[1:] or [""]
for suf in suffixes:
    print(f"## suffix '{suf}'")
    data = {(a, b): load(a, b, suf) for a in ARMS for b in BENCHES}
    for b in BENCHES:
        for a in ARMS:
            d = data[(a, b)]
            if d:
                s = stats(d)
                summ = ROOT / "runs" / f"q4_{a}" / "eval" / f"{b}_think{suf}.summary.json"
                tps = json.loads(summ.read_text()).get("agg_tok_s") if summ.exists() else None
                print(f"{b:11s} {a:5s} n={s['n']} acc={s['acc']:.1f} think={s['think']:.0f} tok={s['tok']:.0f} "
                      f"noans={s['noans']} cap={s['cap']} tok/s={tps and round(tps)}")
    for ref in ("stock", "d1"):
        for a in ("d1", "T2", "T3"):
            if a == ref: continue
            W = L = 0; parts = []; tw = tl = 0
            for b in BENCHES:
                x, y = data[(a, b)], data[(ref, b)]
                if not x or not y: continue
                ids = [i for i in x if i in y]
                w = sum(x[i]["ok"] and not y[i]["ok"] for i in ids); l = sum(y[i]["ok"] and not x[i]["ok"] for i in ids)
                fw = sum(x[i]["think_tokens"] < y[i]["think_tokens"] for i in ids); fl = sum(x[i]["think_tokens"] > y[i]["think_tokens"] for i in ids)
                same = sum(x[i]["text"] == y[i]["text"] for i in ids)
                parts.append(f"{b}: +{w}/-{l} p={sign_p(w,l):.2f} fewer-think {fw}/{fl} identical-text {same}/{len(ids)}")
                W += w; L += l; tw += fw; tl += fl
            if parts:
                print(f"{a} vs {ref}: " + " | ".join(parts) + f" || pooled +{W}/-{L} p={sign_p(W,L):.3f}; think fewer/more {tw}/{tl} p={sign_p(tw,tl):.3g}")
