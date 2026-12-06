"""Figure: Looped Qwen4-35B headline claims vs our three-repeat rerun (their adapter, harness, settings)."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE, ORANGE, INK, SEC, GRID, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
suites = [("LiveCodeBench v6", 60, {"stock": [36, 34, 40], "t3": [34, 35, 39]}, {"stock": 29, "t3": 40}, "+14 / −16"),
          ("AIME 2024", 30, {"stock": [27, 27, 28], "t3": [26, 27, 28]}, {"stock": 26, "t3": 28}, "+2 / −3"),
          ("AIME 2025", 30, {"stock": [27, 25, 28], "t3": [27, 28, 27]}, {"stock": 26, "t3": 27}, "+3 / −1")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.6), facecolor=BG)
fig.subplots_adjust(left=0.06, right=0.985, top=0.74, bottom=0.2, wspace=0.28)
for ax, (name, n, ours, claim, wl) in zip(axes, suites):
    ax.set_facecolor(BG)
    lo, hi = (40, 75) if n == 60 else (75, 100)
    for k, (arm, col) in enumerate((("stock", "#8f8d86"), ("t3", ORANGE))):
        ys = [100 * v / n for v in ours[arm]]
        # jitter identical values sideways so every run is visible
        seen = {}
        for y in ys:
            j = seen.get(round(y, 2), 0); seen[round(y, 2)] = j + 1
            ax.plot(k + 0.12 + 0.075 * j, y, "o", ms=9, color=col, mec=BG, mew=1.5, zorder=3)
        m = sum(ys) / 3
        ax.plot([k - 0.02, k + 0.4], [m, m], color=col, lw=2, zorder=2)
        ax.text(k + 0.43, m, f"{m:.1f}", va="center", ha="left", color=INK, fontsize=10)
        c = 100 * claim[arm] / n
        ax.plot(k - 0.2, c, "D", ms=9, mfc=BG, mec=col, mew=2, zorder=3)
        ax.text(k - 0.2, c + (hi - lo) * 0.035, f"{c:.1f}", ha="center", va="bottom", color=SEC, fontsize=10)
    ax.set_xlim(-0.55, 1.75); ax.set_ylim(lo, hi)
    ax.set_xticks([0.05, 1.05]); ax.set_xticklabels(["Stock model", "Looped adapter"], color=INK)
    ax.tick_params(length=0, colors=SEC); ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"{name}  ·  {n} problems", loc="left", color=INK, fontsize=12.5, fontweight="bold", pad=10)
    ax.text(0.0, -0.17, "Solved by one only: looped {}, stock {}".format(*[x.strip(" +"+chr(8722)) for x in wl.split("/")]), transform=ax.transAxes, color=SEC, fontsize=10)
axes[0].set_ylabel("Problems solved (%)", color=SEC)
fig.text(0.06, 0.935, "Qwen4: the published gains from looping do not appear in three reruns", fontsize=16, fontweight="bold", color=INK)
fig.text(0.06, 0.885, "The released adapter, run with its author's own serving code, test harness, prompts, grader and settings. "
         "Three independent runs per model.", fontsize=10.5, color=SEC)
h = [Line2D([], [], marker="D", ls="", ms=9, mfc=BG, mec=SEC, mew=2, label="Published (single run)"),
     Line2D([], [], marker="o", ls="", ms=9, color=SEC, mec=BG, label="Our runs"),
     Line2D([], [], color=SEC, lw=2, label="Mean of our runs"),
     Line2D([], [], marker="s", ls="", ms=9, color="#8f8d86", label="Stock model"),
     Line2D([], [], marker="s", ls="", ms=9, color=ORANGE, label="Looped adapter")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.055, 0.86), ncol=5, frameon=False, fontsize=10, labelcolor=INK, handletextpad=0.4, columnspacing=1.6)
fig.text(0.06, 0.035, "Between two runs of the same unmodified model, 6–12 of 60 LiveCodeBench results and 1–3 of 30 AIME results flip. "
         "Y-axes are zoomed and differ between panels.", fontsize=9.5, color=SEC)
fig.savefig("article/fig6_recheck.png", dpi=200, facecolor=BG)
