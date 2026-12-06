"""Illustrations for an X post: stock Qwen3.6-35B-A3B vs stock Qwen4-35B-A3B reasoning length. 16:9 PNGs in figs/."""
import json, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, SEC, GRID, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
B = [("gsm8k_test", "GSM8K"), ("math500", "MATH-500"), ("mmlupro", "MMLU-Pro")]
D = {}
for k, name in B:
    a = {r["id"]: r for r in map(json.loads, open(f"runs/a3b_stock/eval_budget/{k}_think_T1.jsonl"))}
    q = {r["id"]: r for r in map(json.loads, open(f"runs/q4_stock/eval/{k}_think.jsonl"))}
    ids = sorted(set(a) & set(q)); assert len(ids) == 150
    D[name] = dict(a=[a[i]["think_tokens"] for i in ids], q=[q[i]["think_tokens"] for i in ids],
                   aa=100 * sum(a[i]["ok"] for i in ids) / 150, qa=100 * sum(q[i]["ok"] for i in ids) / 150)
FOOT = ("Unmodified models, same 150 problems per benchmark, thinking on, greedy decoding.\n"
        "Qwen3.6-35B-A3B: 8-bit, 14,336-token thinking budget.  Qwen4-35B-A3B: FP8, default effort, 16,384-token cap.")
def base(title, sub):
    fig = plt.figure(figsize=(16, 9), facecolor=BG)
    fig.text(0.05, 0.925, title, fontsize=29, fontweight="bold", color=INK)
    fig.text(0.05, 0.89, sub, fontsize=16.5, color=SEC, va="top", linespacing=1.4)
    fig.text(0.05, 0.028, FOOT, fontsize=12.5, color=SEC, va="bottom", linespacing=1.5)
    return fig
def clean(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0, colors=SEC)

# 1. mean thinking tokens
fig = base("Qwen4 thinks 6–18× less than Qwen3.6 on the same problems",
           "Mean thinking tokens per problem. Accuracy in brackets.")
for i, (name, d) in enumerate(D.items()):
    ax = fig.add_axes([0.16, 0.62 - i * 0.235, 0.78, 0.17]); clean(ax); ax.set_xlim(0, 7600)
    a, q = st.mean(d["a"]), st.mean(d["q"])
    ax.barh([1, 0], [a, q], height=0.62, color=[BLUE, ORANGE], zorder=3)
    ax.text(a + 90, 1, f"{a:,.0f}", va="center", fontsize=17, fontweight="bold", color=INK)
    ax.text(a + 90 + 520, 1, f"({d['aa']:.1f}%)", va="center", fontsize=13.5, color=SEC)
    ax.text(q + 90, 0, f"{q:,.0f}", va="center", fontsize=17, fontweight="bold", color=INK)
    ax.text(q + 90 + 400, 0, f"({d['qa']:.1f}%)    {a/q:.0f}× fewer", va="center", fontsize=13.5, color=SEC)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["Qwen3.6-35B", "Qwen4-35B"], color=INK, fontsize=16)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    ax.set_xticks([0, 2000, 4000, 6000]); ax.set_xticklabels(["0", "2,000", "4,000", "6,000"] if i == 2 else [])
    ax.text(-0.19, 0.5, name, transform=ax.transAxes, fontsize=18, fontweight="bold", color=INK, va="center")
fig.savefig("figs/x1_mean_tokens.png", dpi=110, facecolor=BG); plt.close(fig)

# 2. per-problem scatter
nless = sum(q < a for d in D.values() for a, q in zip(d["a"], d["q"]))
fig = base(f"Qwen4 reasons less on {nless} of 450 problems",
           "Each dot is one problem: thinking tokens used by Qwen3.6-35B (across) and Qwen4-35B (up).\nBelow the dashed line, Qwen4 used fewer. Qwen3.6 dots pile up at its 14,336-token thinking budget.")
for i, (name, d) in enumerate(D.items()):
    ax = fig.add_axes([0.075 + i * 0.315, 0.175, 0.265, 0.565]); clean(ax)
    ax.plot([8, 20000], [8, 20000], color=SEC, lw=1.5, ls=(0, (4, 4)), zorder=1)
    ax.scatter(d["a"], d["q"], s=42, color=ORANGE, edgecolor=BG, linewidth=0.8, alpha=0.9, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(8, 20000); ax.set_ylim(8, 20000)
    ax.grid(True, which="major", color=GRID, lw=1); ax.set_axisbelow(True); ax.minorticks_off()
    t = [10, 100, 1000, 10000]; ax.set_xticks(t); ax.set_yticks(t)
    ax.set_xticklabels(["10", "100", "1k", "10k"]); ax.set_yticklabels(["10", "100", "1k", "10k"] if i == 0 else [])
    ax.set_title(name, loc="left", fontsize=19, fontweight="bold", color=INK, pad=12)
    ax.set_xlabel("Qwen3.6-35B thinking tokens", color=SEC, fontsize=13.5, labelpad=8)
    if i == 0: ax.set_ylabel("Qwen4-35B thinking tokens", color=SEC, fontsize=13.5, labelpad=8)
    ax.text(9500, 14500, "equal", color=SEC, fontsize=12, rotation=45, ha="right", va="center")
fig.savefig("figs/x2_per_problem.png", dpi=110, facecolor=BG); plt.close(fig)

# 3. the typical problem (medians, dumbbell on a log axis)
fig = base("On a typical problem, Qwen4 writes 25–37× less reasoning",
           "Median thinking tokens per problem (log scale).")
ax = fig.add_axes([0.17, 0.2, 0.76, 0.52]); clean(ax)
for y, (name, d) in zip([2, 1, 0], D.items()):
    a, q = st.median(d["a"]), st.median(d["q"])
    ax.plot([q, a], [y, y], color=GRID, lw=6, solid_capstyle="round", zorder=1)
    ax.scatter([a], [y], s=520, color=BLUE, edgecolor=BG, linewidth=2, zorder=3)
    ax.scatter([q], [y], s=520, color=ORANGE, edgecolor=BG, linewidth=2, zorder=3)
    ax.text(a * 1.22, y, f"{a:,.0f}", va="center", ha="left", fontsize=19, fontweight="bold", color=INK)
    ax.text(q / 1.22, y, f"{q:,.0f}", va="center", ha="right", fontsize=19, fontweight="bold", color=INK)
    ax.text((a * q) ** 0.5, y + 0.2, f"{a/q:.0f}× less", va="bottom", ha="center", fontsize=15, color=SEC)
ax.set_xscale("log"); ax.set_xlim(18, 12000); ax.set_ylim(-0.6, 2.7); ax.minorticks_off()
ax.set_xticks([30, 100, 300, 1000, 3000, 10000]); ax.set_xticklabels(["30", "100", "300", "1,000", "3,000", "10,000"])
ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
ax.set_yticks([2, 1, 0]); ax.set_yticklabels(list(D), fontsize=19, fontweight="bold", color=INK)
ax.scatter([], [], s=260, color=ORANGE, label="Qwen4-35B"); ax.scatter([], [], s=260, color=BLUE, label="Qwen3.6-35B")
ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.2), ncol=2, frameon=False, fontsize=16, labelcolor=INK, handletextpad=0.3, columnspacing=1.8)
fig.savefig("figs/x3_typical_problem.png", dpi=110, facecolor=BG); plt.close(fig)
print({n: (round(st.mean(d["a"])), round(st.mean(d["q"])), st.median(d["a"]), st.median(d["q"]), round(d["aa"],1), round(d["qa"],1)) for n, d in D.items()}, nless)
