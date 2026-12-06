"""Figures for the article "Can a small looped adapter make Qwen think less?" -> article/*.png (16:9)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
GREY, GREY2, BLUE, ORANGE = "#a8a69f", "#cfcdc6", "#2a78d6", "#eb6834"
INK, SEC, GRID, BG, CARD = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#f3f2ee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
W, H = 16, 9
def base(title, sub, foot):
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    fig.text(0.05, 0.925, title, fontsize=28, fontweight="bold", color=INK)
    fig.text(0.05, 0.89, sub, fontsize=16, color=SEC, va="top", linespacing=1.4)
    fig.text(0.05, 0.028, foot, fontsize=12.5, color=SEC, va="bottom", linespacing=1.5)
    return fig
def clean(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0, colors=SEC)
def legend(fig, items, x=0.05, y=0.805):
    ax = fig.add_axes([0, 0, 1, 1], zorder=5); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for name, col in items:
        ax.add_patch(FancyBboxPatch((x, y - 0.011), 0.016, 0.022, boxstyle="round,pad=0,rounding_size=0.003", fc=col, ec="none", mutation_aspect=W / H))
        t = fig.text(x + 0.023, y, name, fontsize=15, color=INK, va="center")
        fig.canvas.draw(); x = t.get_window_extent().x1 / fig.bbox.width + 0.03
def panel(ax, title, rows, xmax, fmt="{:,.0f}", ticks=None):
    """rows: (label, value, color, note)"""
    clean(ax); n = len(rows); ax.set_xlim(0, xmax); ax.set_ylim(-0.6, n - 0.4)
    for i, (lab, v, col, note) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y, v, height=0.64, color=col, zorder=3)
        t = ax.text(v + xmax * 0.012, y, fmt.format(v), va="center", fontsize=15, fontweight="bold", color=INK)
        if note:
            ax.figure.canvas.draw(); x1 = ax.transData.inverted().transform(t.get_window_extent())[1][0]
            ax.text(x1 + xmax * 0.012, y, note, va="center", fontsize=12.5, color=SEC)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1], color=INK, fontsize=14)
    ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    if ticks: ax.set_xticks(ticks); ax.set_xticklabels([f"{t:,}" for t in ticks], fontsize=12)
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color=INK, pad=10)

# ---------- 1. what a looped model is ----------
fig = base("A looped model runs its middle layers twice per token",
           "The idea: do part of the reasoning inside the network, so less of it has to be written out as thinking tokens.", 
           "Schematic. In the adapters tested here the base model's weights stay frozen; only small low-rank add-ons and the gate are trained.")
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, 9)
def box(x, y, w, h, text, fc, tc=INK, fs=15, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else None, linespacing=1.35)
def arrow(x0, y0, x1, y1, col=SEC, rad=0.0, lw=2.2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18, lw=lw, color=col, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
for y, name in ((5.0, "Standard model"), (2.0, "Looped model")):
    ax.text(0.8, y + 1.55, name, fontsize=19, fontweight="bold", color=INK)
    ax.text(0.8, y + 0.5, "tokens\nso far", fontsize=14, color=SEC, va="center", linespacing=1.3)
    arrow(1.95, y + 0.5, 2.6, y + 0.5)
    box(2.7, y, 2.9, 1.0, "early layers", CARD)
    arrow(5.7, y + 0.5, 6.4, y + 0.5)
    arrow(9.9, y + 0.5, 10.6, y + 0.5)
    box(10.7, y, 2.9, 1.0, "late layers", CARD)
    arrow(13.7, y + 0.5, 14.35, y + 0.5)
    ax.text(14.45, y + 0.5, "next\ntoken", fontsize=14, color=SEC, va="center", linespacing=1.3)
box(6.5, 5.0, 3.3, 1.0, "middle layers\nrun once", GREY2)
box(6.5, 2.0, 3.3, 1.0, "middle layers\nrun twice", ORANGE, tc="white", bold=True)
arrow(9.35, 1.95, 6.95, 1.95, col=ORANGE, rad=-0.75, lw=2.6)
ax.add_patch(plt.Circle((8.15, 1.02), 0.3, fc=BG, ec=ORANGE, lw=2.6, zorder=6)); ax.text(8.15, 1.02, "g", ha="center", va="center", fontsize=15, color=ORANGE, fontweight="bold", zorder=7)
ax.text(8.65, 0.98, "gate: how much of the first pass\nthe second pass gets to see", fontsize=13.5, color=SEC, va="center", linespacing=1.35)
ax.text(6.5, 3.2, "+ small trained adapter", fontsize=13.5, color=ORANGE, fontweight="bold")
fig.savefig("article/fig1_looped_model.png", dpi=120, facecolor=BG); plt.close(fig)

# ---------- 2. Qwen3.6 / 3.5: stock -> fine-tune only -> looped ----------
fig = base("Qwen3.5 and Qwen3.6: looping cuts thinking beyond fine-tuning",
           "Mean thinking tokens per problem. Accuracy in brackets.",
           "150 problems per benchmark, same thinking budget for every arm. Fine-tune only = the same training data and recipe without the loop.\n"
           "Qwen3.6-35B: mean of 5 training seeds. Qwen3.5-35B: mean of 2 seeds; stock was not run on MMLU-Pro.")
legend(fig, [("Stock model", GREY), ("Fine-tune only (no loop)", BLUE), ("Looped adapter", ORANGE)])
D = {("Qwen3.6-35B", "GSM8K"): [(2822, 96.7), (747, 96.5), (268, 95.3)], ("Qwen3.6-35B", "MATH-500"): [(6243, 94.0), (1918, 92.9), (1286, 91.2)],
     ("Qwen3.6-35B", "MMLU-Pro"): [(6051, 85.3), (1697, 84.0), (1134, 83.1)],
     ("Qwen3.5-35B", "GSM8K"): [(3118, 96.7), (597, 96.7), (285, 97.3)], ("Qwen3.5-35B", "MATH-500"): [(6177, 93.3), (2555, 90.7), (1072, 92.3)],
     ("Qwen3.5-35B", "MMLU-Pro"): [None, (4346, 84.7), (1099, 85.3)]}
for k, ((model, bench), vals) in enumerate(D.items()):
    r, c = divmod(k, 3)
    ax = fig.add_axes([0.095 + c * 0.31, 0.47 - r * 0.33, 0.225, 0.22])
    rows = [(n, v[0], col, f"({v[1]:.1f}%)") for n, v, col in zip(["Stock", "Fine-tune", "Looped"], vals, [GREY, BLUE, ORANGE]) if v]
    panel(ax, f"{model} · {bench}", rows, 9300, ticks=[0, 2000, 4000, 6000])
    if not vals[0]: ax.set_ylim(-0.6, 2.6); ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["Looped", "Fine-tune", "Stock"], color=INK, fontsize=14); ax.text(80, 2, "not measured", va="center", fontsize=12.5, color=SEC)
    if vals[0]:
        for b in ax.patches: pass
    # re-place bars when stock missing
    if not vals[0]:
        for p_, y in zip(ax.patches, [1, 0]): p_.set_y(y - 0.32)
        for t_ in ax.texts[:-1]: t_.set_y(t_.get_position()[1] - 0)
fig.savefig("article/fig2_qwen36_loop.png", dpi=120, facecolor=BG); plt.close(fig)

# ---------- 3. link cut ----------
fig = base("Cut the link between passes and the long reasoning returns",
           "Qwen3.6-35B on GSM8K, mean thinking tokens per problem. \"Link cut\" is the same looped adapter with the gate forced\nto zero at test time, so the second pass no longer sees the first.",
           "150 problems, same thinking budget. Accuracy: stock 96.7%, link cut 96.7%, fine-tune only 96.0%, looped 97.3% (training seed 0).\n"
           "A second seed gives the same pattern: 269 tokens looped, 2,334 with the link cut. Longer on 150 of 150 problems in both seeds.")
ax = fig.add_axes([0.24, 0.17, 0.68, 0.55])
panel(ax, "", [("Stock model", 2822, GREY, ""), ("Looped adapter,\nlink cut", 2145, ORANGE, "second pass no longer sees the first"),
               ("Fine-tune only\n(no loop)", 676, BLUE, ""), ("Looped adapter", 253, ORANGE, "second pass reads the first through a gate about 1% open")], 4300, ticks=[0, 1000, 2000, 3000])
ax.set_yticklabels(ax.get_yticklabels(), fontsize=16)
fig.savefig("article/fig3_link_cut.png", dpi=120, facecolor=BG); plt.close(fig)

# ---------- 4. Qwen4 ----------
fig = base("On Qwen4, no looped adapter beats plain fine-tuning",
           "Mean thinking tokens per problem. Accuracy in brackets. Every trained arm lands near the stock model's own low-effort setting.",
           "Qwen4-35B-A3B, trained on 2,185 verified reasoning traces 65% shorter than its own. Trained arms: mean of 2 seeds. Same thinking budget for every arm.\n"
           "LiveCodeBench v6 (60 problems) and AIME 2025 (30): 3 repeats each. MATH-500: 150 problems, one run.\n"
           "No looped arm is consistently shorter or more accurate than fine-tune only across both seeds.")
legend(fig, [("Stock model (highest / low effort)", GREY), ("Fine-tune only (no loop)", BLUE), ("Looped adapters, three designs", ORANGE)])
names = ["Stock, highest effort", "Stock, low effort", "Fine-tune only", "Loop: original recipe", "Loop: open channel", "Loop: per-token gate"]
cols = [GREY, GREY2, BLUE, ORANGE, ORANGE, ORANGE]
Q = {"MATH-500": ([509, 309, 382, 412, 393, 347], [93.3, 93.3, 94.3, 93.3, 94.3, 93.7], 760, [0, 200, 400]),
     "AIME 2025": ([7441, 6527, 7124, 7305, 8202, 6983], [90.0, 81.1, 90.0, 88.4, 87.3, 90.0], 12200, [0, 4000, 8000]),
     "LiveCodeBench v6": ([9888, 8538, 8567, 8945, 8819, 8608], [67.8, 58.3, 58.9, 61.4, 60.3, 58.4], 14800, [0, 4000, 8000])}
for c, (bench, (tk, acc, xmax, ticks)) in enumerate(Q.items()):
    ax = fig.add_axes([0.215 + c * 0.265, 0.19, 0.215, 0.52])
    panel(ax, bench, [(n, t, col, f"({a:.1f}%)") for n, t, col, a in zip(names, tk, cols, acc)], xmax, ticks=ticks)
    if c: ax.set_yticklabels([])
fig.savefig("article/fig4_qwen4.png", dpi=120, facecolor=BG); plt.close(fig)
