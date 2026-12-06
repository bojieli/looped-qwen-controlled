"""The three looped designs tried on Qwen4, as one schematic."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
GREY, BLUE, ORANGE, INK, SEC, GRID, BG, CARD = "#8f8d86", "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#f3f2ee"
plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(16, 9), facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, 9)
ax.text(0.8, 8.05, "The three looped designs we tried on Qwen4 differ in the gate\nbetween the first and second pass", fontsize=25, fontweight="bold", color=INK, va="center", linespacing=1.35)
def box(x, y, w, h, label, fc, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1", fc=fc, ec="none"))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=11.5, fontweight="bold", color=tc, linespacing=1.25)
def arr(x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=18, lw=2, color=SEC))
def gate(x, y, r=0.2, fill=0.25):
    ax.add_patch(Circle((x, y), r, fc=BG, ec=INK, lw=2, zorder=3))
    ax.add_patch(Circle((x, y), r * fill, fc=INK, ec="none", zorder=4))
P = [("DESIGN 1", "Original design", "one", "One gate for the whole model", "The second pass sees a small, learned share\nof what the first pass produced.", "0.2% open"),
     ("DESIGN 2", "Revised design, same author", "one+", "One gate, made easier to open", "The first pass's signal is rescaled to full\nstrength and the gate is trained 12× faster.", "1.9% open"),
     ("DESIGN 3", "Per-token gate, as in GLM-5.4", "many", "A separate gate for every token", "Each token decides for itself how much of\neach pass to keep, as in Z.ai's looped model.", "0.01–0.05% open")]
for k, (step, title, kind, head, desc, opened) in enumerate(P):
    x = 0.8 + k * 4.95; w = 4.5
    ax.add_patch(FancyBboxPatch((x, 0.85), w, 6.05, boxstyle="round,pad=0,rounding_size=0.12", fc=CARD, ec="none"))
    ax.text(x + 0.35, 6.45, step, fontsize=13.5, color=SEC, va="center", fontweight="bold")
    ax.text(x + 0.35, 6.0, title, fontsize=16.5, fontweight="bold", color=INK, va="center")
    y = 4.85
    box(x + 0.35, y - 0.4, 1.35, 0.8, "Middle layers\npass 1", ORANGE); box(x + w - 1.7, y - 0.4, 1.35, 0.8, "Middle layers\npass 2", ORANGE)
    arr(x + 1.72, x + w - 1.72, y)
    cx = x + w / 2
    if kind == "many":
        for dx in (-0.36, -0.12, 0.12, 0.36): gate(cx + dx, y, r=0.105, fill=0.3)
    else:
        gate(cx, y, r=0.24 if kind == "one" else 0.24, fill=0.2 if kind == "one" else 0.45)
        if kind == "one+": ax.text(cx, y + 0.42, "×12", ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
    ax.text(cx, y - 0.62, "gate" if kind != "many" else "gates", ha="center", va="center", fontsize=12, color=SEC)
    ax.text(x + 0.35, 3.55, head, fontsize=16, fontweight="bold", color=INK, va="center")
    ax.text(x + 0.35, 3.2, desc, fontsize=12.5, color=SEC, va="top", linespacing=1.4)
    ax.text(x + 0.35, 1.95, "Gate after training on Qwen4", fontsize=12.5, color=SEC, va="center")
    ax.text(x + 0.35, 1.45, opened, fontsize=22, fontweight="bold", color=INK, va="center")
ax.text(0.8, 0.42, "All three were trained on the same 2,185 examples for the same number of steps as the version without a loop, twice each.\nIn none of them did the gate open far enough for the second pass to matter.", fontsize=12, color=SEC, va="center", linespacing=1.5)
fig.savefig("article/fig10_three_designs.png", dpi=120, facecolor=BG); plt.close(fig)
