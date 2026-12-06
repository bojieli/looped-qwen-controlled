"""Article figures built from real outputs of Qwen3.6-35B (first training run): reasoning side by side, per-problem scatter, medians."""
import json, sys, textwrap, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, "tools"); import benchlib
GREY, BLUE, ORANGE, INK, SEC, GRID, BG, CARD = "#8f8d86", "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#f3f2ee"
W, H = 16, 9
L = lambda p: {r["id"]: r for r in map(json.loads, open(p))}
def arms(b): return (L(f"runs/a3b_stock/eval_budget/{b}_think_T1.jsonl"), L(f"runs/v3_a3b_ctrl/eval_budget/{b}_think_T2.jsonl"), L(f"runs/v3_a3b_loop/eval_budget/{b}_think_T2.jsonl"))
def think(t): return t.split("</think>")[0].replace("<think>", "").strip()
def wrap(t, width):
    out = []
    for para in t.split("\n"):
        w = textwrap.wrap(para, width, replace_whitespace=False, drop_whitespace=False) or [""]
        out += [w[0].rstrip()] + [x.strip() for x in w[1:]]
    return out
def fit(text, w_in, h_in, ncols, fs_max, gap=0.25):
    fs = fs_max
    while fs > 2:
        cw, lh = 0.602 * fs / 72, 1.32 * 1.2 * fs / 72
        colw = (w_in - gap * (ncols - 1)) / ncols
        lines = wrap(text, max(10, int(colw / cw))); per = int(h_in / lh)
        if len(lines) <= per * ncols: return fs, lines, per, colw
        fs -= 0.1
    raise SystemExit("does not fit")
def traces(out, title, problem, panels, foot):
    """panels: (name, colour, record, x, w, ncols, fs_max)"""
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    fig.text(0.04, 0.93, title, fontsize=24, fontweight="bold", color=INK)
    fig.text(0.04, 0.885, "Question:  " + "\n".join(textwrap.wrap(problem, 145)), fontsize=12.5, color=SEC, va="top", linespacing=1.4, parse_math=False)
    top, bot, pad = 0.735, 0.075, 0.012
    bg = fig.add_axes([0, 0, 1, 1], zorder=0); bg.axis("off"); bg.set_xlim(0, 1); bg.set_ylim(0, 1)
    for name, col, r, x, w, ncols, fsm in panels:
        fig.text(x, top + 0.066, name, fontsize=16, fontweight="bold", color=INK)
        fig.text(x, top + 0.033, f"{r['think_tokens']:,} tokens of thinking", fontsize=14.5, color=SEC)
        h = top - bot + 0.015
        bg.add_patch(FancyBboxPatch((x, bot), w, h, boxstyle="round,pad=0,rounding_size=0.008", fc=CARD, ec="none", mutation_aspect=W / H))
        bg.add_patch(FancyBboxPatch((x, bot + h - 0.007), w, 0.007, boxstyle="square,pad=0", fc=col, ec="none"))
        fs, lines, per, colw = fit(think(r["text"]), (w - 2 * pad) * W, (top - bot - 2 * pad * W / H) * H, ncols, fsm)
        for c in range(ncols):
            chunk = lines[c * per:(c + 1) * per]
            if chunk: fig.text(x + pad + c * (colw + 0.25) / W, bot + top - bot - pad * W / H, "\n".join(chunk), family="DejaVu Sans Mono", fontsize=fs, color=INK, va="top", linespacing=1.32, parse_math=False)
    fig.text(0.04, 0.028, foot, fontsize=12, color=SEC)
    fig.savefig(out, dpi=140, facecolor=BG); plt.close(fig)
S, C, O = arms("gsm8k_test"); pid = "gsm8k_test/102"
item = {it["id"]: it for it in benchlib.load_bench("gsm8k_test", 150)}[pid]
prob = item["prompt"].split("\n\nPut your final answer")[0].strip().replace("\n", " ").replace("  ", " ")
assert S[pid]["ok"] and C[pid]["ok"] and O[pid]["ok"]
FOOT = "Complete, unedited reasoning of each version on the same question; all answered correctly. Longer text is set smaller only so that all of it fits."
traces("article/fig0_one_question.png", f"One question: Qwen3.6 thinks for {S[pid]['think_tokens']:,} tokens, {O[pid]['think_tokens']} with a looped adapter", prob,
       [("Qwen3.6, original", GREY, S[pid], 0.04, 0.60, 4, 12), ("Qwen3.6 + looped adapter", ORANGE, O[pid], 0.665, 0.295, 1, 15)], FOOT)
traces("article/fig2_three_versions.png", f"Training without a loop already gets to {C[pid]['think_tokens']} tokens; the loop reaches {O[pid]['think_tokens']}", prob,
       [("Original", GREY, S[pid], 0.04, 0.41, 3, 12), ("Same training, no loop", BLUE, C[pid], 0.47, 0.245, 1, 13), ("Looped adapter", ORANGE, O[pid], 0.735, 0.225, 1, 13)], FOOT)

# shared chart helpers
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15})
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
B = [("gsm8k_test", "Grade-school math"), ("math500", "Competition math"), ("mmlupro", "Mixed-subject exam")]

# per-problem scatter: looped vs no-loop
stats = {}
fig = base("The looped adapter thinks less on most problems, but not all",
           "Each dot is one problem: thinking tokens with the same training but no loop (across) and with the looped adapter (up).\nDots below the dashed line are problems where the looped adapter thought less.",
           "Qwen3.6-35B, 150 problems per test (GSM8K, MATH-500, MMLU-Pro), first of five training runs. Both axes are logarithmic.")
for i, (k, name) in enumerate(B):
    S_, C_, O_ = arms(k); ids = sorted(set(C_) & set(O_))
    x = [max(C_[j]["think_tokens"], 20) for j in ids]; y = [max(O_[j]["think_tokens"], 20) for j in ids]
    less = sum(O_[j]["think_tokens"] < C_[j]["think_tokens"] for j in ids); stats[name] = (less, len(ids))
    ax = fig.add_axes([0.075 + i * 0.315, 0.175, 0.265, 0.53]); clean(ax)
    ax.plot([20, 20000], [20, 20000], color=SEC, lw=1.5, ls=(0, (4, 4)), zorder=1)
    ax.scatter(x, y, s=42, color=ORANGE, edgecolor=BG, linewidth=0.8, alpha=0.9, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(20, 20000); ax.set_ylim(20, 20000); ax.minorticks_off()
    ax.grid(True, which="major", color=GRID, lw=1); ax.set_axisbelow(True)
    t = [100, 1000, 10000]; ax.set_xticks(t); ax.set_yticks(t); ax.set_xticklabels(["100", "1k", "10k"]); ax.set_yticklabels(["100", "1k", "10k"] if i == 0 else [])
    ax.set_title(name, loc="left", fontsize=19, fontweight="bold", color=INK, pad=30)
    ax.text(0, 1.03, f"looped thought less on {less} of {len(ids)}", transform=ax.transAxes, fontsize=13.5, color=SEC)
    ax.set_xlabel("No loop: thinking tokens", color=SEC, fontsize=13.5, labelpad=8)
    if i == 0: ax.set_ylabel("Looped adapter: thinking tokens", color=SEC, fontsize=13.5, labelpad=8)
fig.savefig("article/fig3_per_problem.png", dpi=120, facecolor=BG); plt.close(fig)

# typical problem: medians of the three versions
fig = base("Qwen3.6: training cuts thinking about 80%, the loop cuts more",
           "Thinking tokens on a typical problem (median, log scale) for three versions of Qwen3.6-35B.",
           "150 problems per test (GSM8K, MATH-500, MMLU-Pro), first of five training runs. Percentages are the reduction from the version to the right.")
ax = fig.add_axes([0.2, 0.2, 0.73, 0.5]); clean(ax); meds = {}
for yv, (k, name) in zip([2, 1, 0], B):
    m = [st.median(d[j]["think_tokens"] for j in d) for d in arms(k)]; meds[name] = m
    ax.plot([m[2], m[0]], [yv, yv], color=GRID, lw=6, solid_capstyle="round", zorder=1)
    for v, col in zip(m, [GREY, BLUE, ORANGE]): ax.scatter([v], [yv], s=520, color=col, edgecolor=BG, linewidth=2, zorder=3)
    ax.text(m[0] * 1.2, yv, f"{m[0]:,.0f}", va="center", ha="left", fontsize=18, fontweight="bold", color=INK)
    ax.text(m[1], yv - 0.2, f"{m[1]:,.0f}", va="top", ha="center", fontsize=18, fontweight="bold", color=INK)
    ax.text(m[2] / 1.2, yv, f"{m[2]:,.0f}", va="center", ha="right", fontsize=18, fontweight="bold", color=INK)
    ax.text((m[0] * m[1]) ** 0.5, yv + 0.17, f"−{100 * (1 - m[1] / m[0]):.0f}%", va="bottom", ha="center", fontsize=14, color=SEC)
    ax.text((m[1] * m[2]) ** 0.5, yv + 0.17, f"−{100 * (1 - m[2] / m[1]):.0f}%", va="bottom", ha="center", fontsize=14, color=SEC)
    ax.text(-0.02, yv, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=18, fontweight="bold", color=INK)
ax.set_xscale("log"); ax.set_xlim(90, 9000); ax.set_ylim(-0.7, 2.6); ax.minorticks_off(); ax.set_yticks([])
ax.set_xticks([100, 300, 1000, 3000]); ax.set_xticklabels(["100", "300", "1,000", "3,000"]); ax.xaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
lx = 0.05
for name, col in [("Looped adapter", ORANGE), ("Same training, no loop", BLUE), ("Original model", GREY)]:
    fig.patches.append(FancyBboxPatch((lx, 0.794), 0.016, 0.022, boxstyle="round,pad=0,rounding_size=0.003", fc=col, ec="none", transform=fig.transFigure, mutation_aspect=W / H))
    t = fig.text(lx + 0.023, 0.805, name, fontsize=15, color=INK, va="center"); fig.canvas.draw(); lx = t.get_window_extent().x1 / fig.bbox.width + 0.03
fig.savefig("article/fig4_typical.png", dpi=120, facecolor=BG); plt.close(fig)
print(stats, meds, S[pid]["think_tokens"], C[pid]["think_tokens"], O[pid]["think_tokens"]); print(prob)
