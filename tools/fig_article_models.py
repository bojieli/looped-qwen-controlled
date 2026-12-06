"""Cover image (5:2) and the eight-model overview: looped adapter vs the same training without a loop."""
import json, os, re, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
GREY, BLUE, ORANGE, INK, SEC, GRID, BG = "#8f8d86", "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans"})
def L(p):
    if not os.path.exists(p) or not os.path.getsize(p): return None
    return {r["id"]: r for r in map(json.loads, open(p))}
def mean(d, ids=None): return st.mean(d[i]["think_tokens"] for i in (ids or d))
SEEDS5 = ["", "_s1", "_s2", "_s3", "_s4"]

# ---------- cover ----------
stock = mean(L("runs/a3b_stock/eval_budget/gsm8k_test_think_T1.jsonl"))
ctrl = st.mean(mean(L(f"runs/v3_a3b_ctrl{s}/eval_budget/gsm8k_test_think_T2.jsonl")) for s in SEEDS5)
loop = st.mean(mean(L(f"runs/v3_a3b_loop{s}/eval_budget/gsm8k_test_think_T2.jsonl")) for s in SEEDS5)
fig = plt.figure(figsize=(20, 8), facecolor=BG)
fig.text(0.05, 0.84, "Can a small looped adapter make Qwen think less?", fontsize=41, fontweight="bold", color=INK)
fig.text(0.05, 0.725, f"Qwen3.6: SFT alone cuts thinking {100*(1-ctrl/stock):.0f}%. Adding the loop cuts {100*(1-loop/ctrl):.0f}% more.", fontsize=29, color=SEC)
ax = fig.add_axes([0.335, 0.13, 0.6, 0.5]); ax.set_facecolor(BG); ax.axis("off")
rows = [("Stock Qwen3.6", stock, GREY), ("No-loop control", ctrl, BLUE), ("Looped adapter", loop, ORANGE)]
for y, (name, v, col) in zip([2, 1, 0], rows):
    ax.add_patch(FancyBboxPatch((0, y - 0.31), v, 0.62, boxstyle=f"round,pad=0,rounding_size={min(v, 28)}", fc=col, ec="none", mutation_aspect=0.62 / 56))
    ax.text(v + 45, y, f"{v:,.0f}", va="center", fontsize=44, fontweight="bold", color=INK)
    ax.text(-45, y, name, va="center", ha="right", fontsize=31, color=INK)
ax.set_xlim(0, 3300); ax.set_ylim(-0.5, 2.5)
fig.text(0.05, 0.045, "Thinking tokens per GSM8K problem, average of five seeds", fontsize=21, color=SEC)
fig.savefig("article/cover_qwen36_bars.png", dpi=100, facecolor=BG); plt.close(fig)
print("cover", round(stock), round(ctrl), round(loop))

# ---------- eight models ----------
def pairs(runs, benches):
    out = []
    for lo, ct in runs:
        for b in benches:
            a, c = L(f"runs/{lo}/{b}_think_T2.jsonl"), L(f"runs/{ct}/{b}_think_T2.jsonl")
            if a and c:
                ids = sorted(set(a) & set(c)); out.append(100 * (mean(a, ids) / mean(c, ids) - 1))
    return out
B3 = ["gsm8k_test", "math500", "mmlupro"]
q4 = {}
for line in open("runs/q4c_logs/analysis.txt"):
    m = re.match(r"(\w+)_s(\d)\s+(\S+)\s+\[.*?\]\s+[\d.]+ \| (\d+)/", line)
    if m: q4[(m[1], m[2], m[3])] = int(m[4])
q4d = [100 * (v / q4[("ctrl", s, b)] - 1) for (a, s, b), v in q4.items() if a != "ctrl"]
M = [("Qwen3.6-35B", "5 seeds", pairs([(f"v3_a3b_loop{s}/eval_budget", f"v3_a3b_ctrl{s}/eval_budget") for s in SEEDS5], B3), "Helps every time"),
     ("Qwen3.5-35B", "2 seeds", pairs([(f"v3_a35_loop{s}/eval_budget", f"v3_a35_ctrl{s}/eval_budget") for s in ["", "_s1"]], B3), "Helps every time"),
     ("Qwen3.5-9B", "3 seeds *", pairs([("v3_9b_loop/eval_s1b", "v3_9b_ctrl/eval_s1b")] + [(f"v3_9b_loop{s}/eval", f"v3_9b_ctrl{s}/eval") for s in ["_s1", "_s2"]], B3[:2]), "One benchmark only"),
     ("Qwen3.8-27B", "3 seeds *", pairs([(f"v3_27b_loop{s}/eval", f"v3_27b_ctrl{s}/eval") for s in ["_s1", "_s2"]] + [("e27/ours_loop", "e27/ours_ctrl")], B3), "Changes direction"),
     ("Qwen3-30B", "3 seeds", pairs([(f"v3_30b_loop{s}/eval_budget", f"v3_30b_ctrl{s}/eval_budget") for s in ["", "_s1", "_s2"]], B3), "No difference"),
     ("Qwen3-Next-80B", "1 seed *", pairs([("v3_80bt_loop/eval", "v3_80bt_ctrl/eval")], B3), "No difference"),
     ("gpt-oss-20b", "1 seed", pairs([("v3_gptoss_loop/eval_budget", "v3_gptoss_ctrl/eval_budget")], B3), "Thinks more"),
     ("Qwen4-35B", "3 looped designs, 2 seeds each", q4d, "No difference")]
fig = plt.figure(figsize=(16, 9), facecolor=BG)
fig.text(0.05, 0.925, "Across eight models, the loop cuts thinking reliably on only two", fontsize=28, fontweight="bold", color=INK)
fig.text(0.05, 0.89, "Change in mean thinking tokens: looped adapter compared with its no-loop control.\nEach dot is one seed on one benchmark. Dots left of the line mean the loop thought less.", fontsize=16, color=SEC, va="top", linespacing=1.4)
ax = fig.add_axes([0.27, 0.17, 0.52, 0.6]); ax.set_facecolor(BG)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0, colors=SEC)
n = len(M)
ax.axvspan(-90, 0, color=ORANGE, alpha=0.05, lw=0); ax.axvline(0, color=INK, lw=1.5, zorder=2)
for k, (name, sub, d, verdict) in enumerate(M):
    y = n - 1 - k
    if k % 2 == 0: pass
    ax.plot([-90, 50], [y - 0.5, y - 0.5], color=GRID, lw=1, zorder=1)
    good = name in ("Qwen3.6-35B", "Qwen3.5-35B")
    for j, v in enumerate(sorted(d)):
        ax.scatter([v], [y + (0.13 if j % 2 else -0.13) * (len(d) > 6)], s=190, color=ORANGE if good else GREY, edgecolor=BG, linewidth=1.5, alpha=0.92, zorder=3)
    ax.text(-0.035, y + 0.13, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=18, fontweight="bold", color=INK)
    ax.text(-0.035, y - 0.22, sub, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=12.5, color=SEC)
    ax.text(1.03, y, verdict, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=16, fontweight="bold" if good else "normal", color=INK if good else SEC)
    print(name, [round(v) for v in sorted(d)])
ax.set_xlim(-90, 50); ax.set_ylim(-0.5, n - 0.5); ax.set_yticks([])
ax.set_xticks([-75, -50, -25, 0, 25]); ax.set_xticklabels(["−75%", "−50%", "−25%", "same", "+25%"], fontsize=14)
ax.text(-45, n - 0.42, "← loop thinks less", ha="center", va="bottom", fontsize=14, color=SEC); ax.text(25, n - 0.42, "loop thinks more →", ha="center", va="bottom", fontsize=14, color=SEC)
fig.text(0.05, 0.028, "Benchmarks: GSM8K, MATH-500 and MMLU-Pro where run. Qwen4: MATH-500, AIME 2024/2025 and LiveCodeBench v6.\n* Evaluated before the thinking budget was applied to every arm, so these three are weaker evidence.", fontsize=12.5, color=SEC, va="bottom", linespacing=1.5)
fig.savefig("article/fig8_eight_models.png", dpi=120, facecolor=BG); plt.close(fig)

# ---------- cover: the eight-model result, simplified (5:2) ----------
fig = plt.figure(figsize=(20, 8), facecolor=BG)
fig.text(0.04, 0.875, "Can a small looped adapter make a model think less?", fontsize=40, fontweight="bold", color=INK, va="center")
fig.text(0.04, 0.775, "On two of the eight models we tested, yes. On the other six, no.", fontsize=26, color=SEC, va="center")
ax = fig.add_axes([0.2, 0.17, 0.76, 0.48]); ax.set_facecolor(BG)
for sp in ax.spines.values(): sp.set_visible(False)
ax.tick_params(length=0, colors=SEC)
ax.axvspan(-90, 0, color=ORANGE, alpha=0.06, lw=0); ax.axvline(0, color=INK, lw=2, zorder=2)
for k, (name, sub, d, verdict) in enumerate(M):
    y = n - 1 - k; good = name in ("Qwen3.6-35B", "Qwen3.5-35B")
    ax.scatter(d, [y] * len(d), s=270, color=ORANGE if good else GREY, edgecolor=BG, linewidth=1.5, alpha=0.9, zorder=3)
    ax.text(-0.02, y, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=22, fontweight="bold" if good else "normal", color=INK)
ax.set_xlim(-90, 50); ax.set_ylim(-0.6, n - 0.4); ax.set_yticks([])
ax.set_xticks([-75, -50, -25, 0, 25]); ax.set_xticklabels(["−75%", "−50%", "−25%", "same", "+25%"], fontsize=19)
ax.set_xlabel("Thinking tokens with the looped adapter, relative to the no-loop control", fontsize=19, color=SEC, labelpad=8)
ax.text(-45, n - 0.3, "← thinks less with the loop", ha="center", va="bottom", fontsize=20, color=SEC)
ax.text(25, n - 0.3, "thinks more →", ha="center", va="bottom", fontsize=20, color=SEC)
fig.savefig("article/cover.png", dpi=100, facecolor=BG); plt.close(fig)
