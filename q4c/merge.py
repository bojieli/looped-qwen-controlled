"""Local: merge phase-2 shards -> filtered concise traces (upstream schema) + statistics + contamination check.
usage: python -I merge.py <eval_items.json> <out_traces.jsonl> <stats.json> <p2 shard files...>"""
import json, re, statistics as st, sys, collections
ev_path, out_path, stats_path, *shards = sys.argv[1:]
CAP = 16384
rows = {}
for f in shards:
    for l in open(f):
        r = json.loads(l); rows[r["id"]] = r
def grams(t, n=8):
    w = re.findall(r"[a-z0-9]+", t.lower()); return {" ".join(w[i:i+n]) for i in range(len(w) - n + 1)}
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
ev = json.load(open(ev_path)) if ev_path != "-" else []
ev_norm = {norm(e["text"]) for e in ev}
# 8-gram index over the eval problem statements; boilerplate instructions shared by >= 5 eval items are ignored
gc = collections.Counter(g for e in ev for g in grams(e["text"]))
ev_grams = {g for g, c in gc.items() if c < 5}
def split(raw):
    pre, _, post = raw.partition("</think>")
    return pre.split("<think>", 1)[-1].strip(), post.strip()
eff_stats = collections.defaultdict(lambda: collections.Counter())
RECALL = re.compile(r"\bstandard\b|known problem|\bclassic\b|i recall|well[- ]known", re.I)
recall_n = 0; exact_n = [0]; neardup_n = [0]
CODE = {"lc_pre2305", "apps_train", "apps_train1", "cc_cf", "cc_atcoder"}
grp = collections.defaultdict(list)
kept, stats, contaminated = [], collections.defaultdict(lambda: collections.Counter()), []
ratios, kt, bt, loweff, per_src = [], [], [], 0, collections.defaultdict(list)
for r in rows.values():
    s = stats[r["source"]]; s["phase2_prompts"] += 1
    # baseline = median reasoning length of the FINISHED xhigh attempts only (truncated attempts are not counted)
    xh = [a["think"] for a in r["attempts"] if a["effort"] == "xhigh" and a["finish"] == "stop"]
    if not xh: s["no_finished_xhigh"] += 1; continue
    med = st.median(xh); b = r["best"]
    for a_ in r["attempts"]:
        e = eff_stats[a_["effort"]]; e["n"] += 1; e["ok"] += bool(a_["ok"]); e["trunc"] += a_["finish"] != "stop"
    if med < 1000: s["baseline_median_lt_1000"] += 1; continue   # rule 1: baseline must be genuinely long
    if not b: s["no_verified"] += 1; continue
    s["verified"] += 1
    ratio = b["think"] / max(1, med)
    if ratio > 0.60: s["ratio_gt_0.6"] += 1; continue
    if b["think"] < 100: s["recalled_lt_100"] += 1; continue      # rule 2: recognised-and-skipped traces, not a length floor
    hit = grams(r["prompt"]) & ev_grams
    if norm(r["prompt"]) in ev_norm or len(hit) >= 3:
        contaminated.append(r["id"]); s["contaminated"] += 1
        exact_n[0] += norm(r["prompt"]) in ev_norm; neardup_n[0] += len(hit) >= 0.3 * max(1, len(grams(r["prompt"])))
        continue
    reas, ans = split(b["text"])
    if not ans: s["no_answer"] += 1; continue
    s["kept"] += 1; ratios.append(ratio); kt.append(b["think"]); bt.append(med); loweff += b["effort"] == "low"
    per_src[r["source"]].append((b["think"], med))
    recall_n += bool(RECALL.search(reas))
    grp["code" if r["source"] in CODE else "math"].append((b["think"], med, ratio, b["effort"] == "low"))
    kept.append({"id": r["id"], "mode": "think", "domain": r["source"], "prompt": r["prompt"], "reasoning": reas, "answer": ans,
                 "tokens": b["total"], "effort_generated": b["effort"], "think_tokens": b["think"], "median_xhigh_think": med})
    d = r.get("direct")
    if d:
        a = split(d["text"])[1] if "</think>" in d["text"] else d["text"].strip()
        if a:
            kept.append({"id": r["id"], "mode": "direct", "domain": r["source"], "prompt": r["prompt"], "reasoning": "", "answer": a, "tokens": d["total"]})
            s["direct"] += 1
with open(out_path, "w") as f:
    for k in kept: f.write(json.dumps(k) + "\n")
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else None
summary = {"by_source": {k: dict(v) for k, v in stats.items()}, "kept_think": len(kt), "kept_direct": sum(1 for k in kept if k["mode"] == "direct"),
           "kept_think_tokens": {"median": st.median(kt) if kt else None, "mean": round(st.mean(kt)) if kt else None},
           "stock_xhigh_median_same_prompts": {"median": st.median(bt) if bt else None, "mean": round(st.mean(bt)) if bt else None},
           "ratio_quantiles": {p: round(q(ratios, p), 3) for p in (0.1, 0.25, 0.5, 0.75, 0.9)} if ratios else {},
           "median_reduction_pct": round(100 * (1 - st.median(ratios)), 1) if ratios else None,
           "share_from_low_effort": round(loweff / max(1, len(kt)), 3),
           "per_source_median_kept_vs_stock": {k: (st.median(a for a, _ in v), st.median(b for _, b in v)) for k, v in per_src.items()},
           "math_vs_code": {k: {"kept": len(v), "median_kept": st.median(x[0] for x in v), "median_baseline": st.median(x[1] for x in v),
                                "median_ratio": round(st.median(x[2] for x in v), 3), "share_low_effort": round(sum(x[3] for x in v) / len(v), 3)} for k, v in grp.items()},
           "code_share_of_kept": round(len(grp["code"]) / max(1, len(kt)), 3),
           "recall_phrasing_share": round(recall_n / max(1, len(kt)), 3),
           "per_effort_phase2": {k: {"attempts": v["n"], "correct_pct": round(100 * v["ok"] / v["n"], 1), "truncated_pct": round(100 * v["trunc"] / v["n"], 1)} for k, v in eff_stats.items()},
           "contamination": {"eval_items": len(ev), "dropped": len(contaminated), "of_which_exact_match": exact_n[0], "of_which_near_duplicate_ge30pct_8grams": neardup_n[0],
                             "rule": "dropped if exact normalised match or >= 3 shared 8-grams with any eval prompt (stock phrases shared by >= 5 eval items ignored)", "ids": contaminated[:20]}}
json.dump(summary, open(stats_path, "w"), indent=1); print(json.dumps(summary, indent=1))
