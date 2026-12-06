"""X-post illustrations: the full reasoning of stock Qwen3.6-35B and stock Qwen4-35B on the same problem, side by side."""
import json, sys, textwrap
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, "tools"); import benchlib
BLUE, ORANGE, INK, SEC, GRID, BG, CARD = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#f3f2ee"
W, H = 16, 9
def think(text):
    t = text.split("</think>")[0].replace("<think>", "").strip()
    return t
def wrap(t, width):
    out = []
    for para in t.split("\n"):
        w = textwrap.wrap(para, width, replace_whitespace=False, drop_whitespace=False) or [""]
        out += [w[0].rstrip()] + [x.strip() for x in w[1:]]
    return out
def card(fig, x, y, w, h, col):
    ax = fig.add_axes([0, 0, 1, 1], zorder=0); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008", fc=CARD, ec="none", mutation_aspect=W / H))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.006), w, 0.006, boxstyle="square,pad=0", fc=col, ec="none"))
def fit(text, w_in, h_in, ncols, gap_in=0.25, fs_max=15):
    """Largest monospace font size at which the wrapped text fits ncols columns of the box."""
    fs = fs_max
    while fs > 2:
        cw, lh = 0.602 * fs / 72, 1.32 * fs / 72
        colw = (w_in - gap_in * (ncols - 1)) / ncols
        lines = wrap(text, max(10, int(colw / cw)))
        per = int(h_in / lh)
        if len(lines) <= per * ncols: return fs, lines, per, colw
        fs -= 0.1
    raise SystemExit("does not fit")
def draw(fig, text, x, y, w, h, ncols, fs_max=15):
    pad = 0.012
    w_in, h_in = (w - 2 * pad) * W, (h - 2 * pad * W / H) * H
    fs, lines, per, colw = fit(text, w_in, h_in, ncols, fs_max=fs_max)
    for c in range(ncols):
        chunk = lines[c * per:(c + 1) * per]
        if chunk:
            fig.text(x + pad + c * (colw + 0.25) / W, y + h - pad * W / H, "\n".join(chunk), family="DejaVu Sans Mono", fontsize=fs,
                     color=INK, va="top", ha="left", linespacing=1.32, parse_math=False)
    return fs
def figure(bench, pid, title, out, ncols, problem=None):
    item = {it["id"]: it for it in benchlib.load_bench(bench, 150)}[pid]
    a = {r["id"]: r for r in map(json.loads, open(f"runs/a3b_stock/eval_budget/{bench}_think_T1.jsonl"))}[pid]
    q = {r["id"]: r for r in map(json.loads, open(f"runs/q4_stock/eval/{bench}_think.jsonl"))}[pid]
    assert a["ok"] and q["ok"]
    fig = plt.figure(figsize=(W, H), facecolor=BG)
    fig.text(0.04, 0.93, title, fontsize=28, fontweight="bold", color=INK)
    prob = problem or item["prompt"].split("\n\nPut your final answer")[0].strip().replace("\n", " ").replace("  ", " ")
    fig.text(0.04, 0.885, "Problem:  " + "\n".join(textwrap.wrap(prob, 125)), fontsize=13.5, color=SEC, va="top", linespacing=1.4, parse_math=False)
    top, bot = 0.735, 0.075
    lx, lw, rx, rw = 0.04, 0.60, 0.665, 0.295
    for x, w, col, name, r in ((lx, lw, BLUE, "Qwen3.6-35B", a), (rx, rw, ORANGE, "Qwen4-35B", q)):
        fig.text(x, top + 0.035, name, fontsize=19, fontweight="bold", color=INK)
        fig.text(x + w, top + 0.035, f"{r['think_tokens']:,} tokens of thinking", fontsize=15.5, fontweight="bold", color=col, ha="right")
        card(fig, x, bot, w, top - bot + 0.015, col)
    fa = draw(fig, think(a["text"]), lx, bot, lw, top - bot, ncols, fs_max=12)
    fq = draw(fig, think(q["text"]), rx, bot, rw, top - bot, 1, fs_max=15)
    fig.text(0.04, 0.03, f"Complete, unedited reasoning of each unmodified model on the same problem (both answered correctly). "
             f"Qwen3.6's text is set smaller only so that all of it fits.", fontsize=12, color=SEC)
    fig.savefig(out, dpi=140, facecolor=BG); plt.close(fig)
    print(out, "fonts", round(fa, 1), round(fq, 1), a["think_tokens"], q["think_tokens"])
figure("gsm8k_test", "gsm8k_test/65", "Same question. Qwen3.6 thinks for 1,724 tokens, Qwen4 for 53.", "figs/x4_trace_gsm8k.png", 4)
figure("math500", "math500/test/algebra/2193.json", "Same equation. Qwen3.6 thinks for 3,964 tokens, Qwen4 for 141.", "figs/x5_trace_math.png", 6, problem="Find all values of x that satisfy the equation  x = √(11 − 2x) + 4.")
