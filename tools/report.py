"""Paired comparison table: every arm vs the stock T=1 run on identical items.

  python tools/report.py stock=runs/X/eval_stock:1 loop_T2=runs/X/eval_loop:2 ...
"""
import json, math, sys
from pathlib import Path
arms = []
for a in sys.argv[1:]:
    name, rest = a.split("=")
    d, T = rest.rsplit(":", 1)
    arms.append((name, Path(d), int(T)))
def load(d, T):
    out = {}
    for p in sorted(d.glob(f"*_T{T}.jsonl")):
        key = p.name[: -len(f"_T{T}.jsonl")]
        out[key] = {r["id"]: r for r in (json.loads(l) for l in p.read_text().split("\n") if l.strip())}
    return out
data = {n: load(d, T) for n, d, T in arms}
ref = arms[0][0]
print(f"| benchmark | arm | acc | n | vs {ref} (+win/-loss) | p (sign test) | mean tokens | capped |")
print("|---|---|---:|---:|---:|---:|---:|---:|")
for key in sorted(data[ref]):
    for n, _, _ in arms:
        if key not in data[n]:
            continue
        ids = [i for i in data[ref][key] if i in data[n][key]]
        if not ids:
            continue
        r = [data[n][key][i] for i in ids]; b = [data[ref][key][i] for i in ids]
        acc = sum(x["ok"] for x in r) / len(r)
        w = sum(x["ok"] and not y["ok"] for x, y in zip(r, b)); l = sum(y["ok"] and not x["ok"] for x, y in zip(r, b))
        m = w + l
        p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, k) for k in range(0, min(w, l) + 1)) / 2 ** m)
        cmp_ = "—" if n == ref else f"{100*(acc - sum(y['ok'] for y in b)/len(b)):+.1f} pp (+{w}/-{l})"
        print(f"| {key} | {n} | {100*acc:.1f}% | {len(r)} | {cmp_} | {'—' if n == ref else f'{p:.3f}'} | "
              f"{sum(x['tokens'] for x in r)/len(r):.0f} | {sum(x['finish'] != 'stop' for x in r)} |")
