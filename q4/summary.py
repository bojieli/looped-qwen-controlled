#!/usr/bin/env python3
"""Held-out NLL / gate table for the Qwen4 runs (from each run's ckpt_best.json and metrics.jsonl)."""
import json
from pathlib import Path

R = Path("/home/ubuntu/loopedqwen-src/runs")
print("| run | best step | NLL T=1 (stock) | NLL T=2 | NLL T=3 | NLL ctrl 1-pass | served NLL | gate openness |")
print("|---|---|---|---|---|---|---|---|")
for arm in ("oc", "glm", "ctrl"):
    for s in (0, 1):
        d = R / f"q4_{arm}_s{s}"
        try:
            meta = json.loads((d / "train" / "ckpt_best.json").read_text())
        except FileNotFoundError:
            continue
        v, step = meta.get("val", {}), meta["step"]
        rows = [json.loads(l) for l in (d / "train" / "metrics.jsonl").read_text().split("\n") if l.strip()]
        row = next((r for r in rows if r["step"] == step), {})
        if arm == "oc":
            gate = f"mean/max |tanh g_state| {100*row.get('mean_abs_tanh_gs', float('nan')):.2f}% / {100*row.get('max_abs_tanh_gs', float('nan')):.2f}%"
        elif arm == "glm":
            gate = (f"beta1 mean {100*row.get('beta0_mean', float('nan')):.2f}% (max {100*row.get('beta0_max', float('nan')):.2f}%), "
                    f"beta2 mean {100*row.get('beta1_mean', float('nan')):.1f}%")
        else:
            gate = "n/a"
        f = lambda k: f"{v[k]:.4f}" if k in v else "-"
        t2 = "-" if arm == "ctrl" else f("nll_t2"); t3 = "-" if arm == "ctrl" else f("nll_t3")
        sv = []
        for suf in ("", "_T3"):
            p = R / f"q4_{arm}_s{s}{suf}" / "eval" / "served_val_nll.json"
            if p.exists() and p.read_text().strip():
                sv.append(f"{json.loads(p.read_text())['nll']:.4f}")
        print(f"| {arm}_s{s} | {step} | {f('nll_base_t1')} | {t2} | {t3} | {f('nll_control_t1')} | {' / '.join(sv)} | {gate} |")
p = R / "q4_stock_tr" / "eval" / "served_val_nll.json"
if p.exists():
    print(f"| stock (served) | - | - | - | - | - | {json.loads(p.read_text())['nll']:.4f} | n/a |")
