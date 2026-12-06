"""Method diagram: same examples, same training, same thinking cap for the looped and no-loop versions."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
GREY, BLUE, ORANGE, INK, SEC, GRID, BG, CARD = "#8f8d86", "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#f3f2ee"
plt.rcParams.update({"font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(16, 9), facecolor=BG)
ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 16); ax.set_ylim(0, 9)
ax.text(0.8, 8.32, "Same examples, same training, same test: only the loop differs", fontsize=28, fontweight="bold", color=INK, va="center")
ax.text(0.8, 7.7, "For Qwen3.5 and Qwen3.6 we trained two adapters each time, one with a loop and one without, and treated them identically.", fontsize=16, color=SEC, va="center")
def card(x, w, step, title, lines):
    ax.add_patch(FancyBboxPatch((x, 0.85), w, 6.05, boxstyle="round,pad=0,rounding_size=0.12", fc=CARD, ec="none"))
    ax.text(x + 0.35, 6.45, step, fontsize=13.5, color=SEC, va="center", fontweight="bold")
    ax.text(x + 0.35, 6.0, title, fontsize=21, fontweight="bold", color=INK, va="center")
    y = 5.3
    for big, small in lines:
        ax.text(x + 0.35, y, big, fontsize=16, fontweight="bold", color=INK, va="center")
        ax.text(x + 0.35, y - 0.3, small, fontsize=12.5, color=SEC, va="top", linespacing=1.35)
        y -= 0.3 + 0.27 * (small.count("\n") + 1) + 0.36
    return y
def arrow(x0, x1):
    ax.add_patch(FancyArrowPatch((x0, 4.0), (x1, 4.0), arrowstyle="-|>", mutation_scale=26, lw=2.5, color=SEC))
card(0.8, 4.5, "STEP 1", "Same examples",
     [("7,320 examples", "rebuilt from the original author's\npublic sources"),
      ("4,557 with reasoning", "worked solutions to math, coding and\nlogic problems, about 1,800 tokens each"),
      ("2,763 with no reasoning", "including 881 problems the model\nitself answered correctly without thinking"),
      ("Filtered", "too long to fit, or reasoning under\n550 characters; no test problems")])
arrow(5.38, 5.82)
y = card(5.9, 4.3, "STEP 2", "Same training",
     [("Supervised fine-tuning", "show a question with its worked answer,\nnudge the model to reproduce it"),
      ("Model frozen", "only the small adapter is trained"),
      ("1,800 steps", "three stages of 600, examples in the\nsame order for both versions")])
for k, (name, col) in enumerate([("with the loop", ORANGE), ("without the loop", BLUE)]):
    ax.add_patch(FancyBboxPatch((6.25 + k * 1.95, y - 0.45), 1.8 if k == 0 else 1.85, 0.6, boxstyle="round,pad=0,rounding_size=0.1", fc=col, ec="none"))
    ax.text(6.25 + k * 1.95 + (0.9 if k == 0 else 0.925), y - 0.15, name, fontsize=13.5, fontweight="bold", color="white", ha="center", va="center")
arrow(10.28, 10.72)
card(10.8, 4.4, "STEP 3", "Same test, same cap",
     [("150 problems per test", "grade-school math, competition math,\nmixed-subject exam"),
      ("16,384 tokens per answer", "for every version, the original included"),
      ("Thinking ends at 14,336", "with the stop sentence from Qwen's\nown documentation"),
      ("Must answer", "a model that tries to stop mid-thought\nis made to finish and answer")])
ax.text(0.8, 0.42, "Qwen4 was trained and paired the same way on its own examples: 2,185 of its own correct solutions, chosen for being much shorter than its usual reasoning.", fontsize=12.5, color=SEC, va="center")
fig.savefig("article/fig9_method.png", dpi=120, facecolor=BG); plt.close(fig)
