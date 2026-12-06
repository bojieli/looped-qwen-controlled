# Qwen3.8-27B — the article's own model, with controls

> **Historical working notes.** Written while the project was running and kept for the record. Parts are superseded: early results here predate the shared thinking budget, the link ablations, the per-token-gate and revised designs, and all Qwen4 work. The current numbers are in [`RESULTS.md`](../RESULTS.md) and the article in [`article/x_article.md`](../article/x_article.md). File names such as `RESULTS_9B.md` in the text refer to the `WORKING_NOTES_*.md` files in this folder.

The "Looped Qwen3.8-27B" post reports its results on this model. Here it is with the two things
the post lacks: a matched no-loop control, and a stock baseline measured at a budget large
enough not to truncate.

Arms, all at a 16384-token thinking cap over the same 150 items:

- **stock** (T=1) — unmodified Qwen3.8-27B
- **ours-ctrl** (T=2) — our matched control: `--mode anchor_reset --no-mixer --force-passes 2`,
  provably a single-pass LoRA model (see `RESULTS.md`), stage 1B
- **ours-loop** (T=2) — our recurrent arm, stage 1B, using the published adapter's own geometry
  (core 24-40, lora_rank 16, coda_lora_layers 12, read from its checkpoint metadata)
- **theirs** (T=2) — the published `Looped-Qwen3.8-27B-adapter`, post-RLVR step 250

## Results

| | MATH-500 | MMLU-Pro |
|---|---|---|
| Stock | 93.3% @ 1,588 tok (2 truncated) | 84.7% @ 2,828 tok (9 truncated) |
| Our control | 92.0% @ **1,091** | 87.3% @ 1,684 |
| Our recurrent | 94.0% @ 1,284 | 90.0% @ 1,452 |
| **Their adapter** | **92.0% @ 1,192** | (evaluating) |

MATH-500, all six pairwise sign tests over the same 150 items — **not one is significant**:

| | wins | p |
|---|---|---|
| stock vs ours-ctrl | 6/4 | 0.7539 |
| stock vs ours-loop | 2/3 | 1.0000 |
| stock vs theirs | 5/3 | 0.7266 |
| ours-ctrl vs ours-loop | 2/5 | 0.4531 |
| **ours-ctrl vs theirs** | **4/4** | **1.0000** |
| ours-loop vs theirs | 4/1 | 0.3750 |

MMLU-Pro, all six pairwise sign tests over the same 150 items — **again none significant**:

| | wins | p |
|---|---|---|
| stock vs ours-loop | 5/13 | 0.0963 |
| ours-loop vs theirs | 12/5 | 0.1435 |
| stock vs ours-ctrl | 4/8 | 0.3877 |
| ours-ctrl vs ours-loop | 6/10 | 0.4545 |
| ours-ctrl vs theirs | 10/7 | 0.6291 |
| **stock vs theirs** | **9/10** | **1.0000** |

So **twelve pairwise tests across two benchmarks, not one significant.** Their adapter gives no
measurable accuracy benefit over stock on either (p = 0.73, p = 1.0000), and is
indistinguishable from our no-loop control on both.

Their adapter compresses hardest of all arms on MMLU-Pro -- 1,216 tokens vs stock's 2,828, a
57% cut -- while gaining nothing in accuracy. That is the pattern across this whole study: the
compression is real and reproducible, the reasoning-improvement claim is not.

### A precision floor worth noting

Their MMLU-Pro number was measured twice: 88.0% (132/150) and 85.3% (128/150). Thinking mode
samples rather than greedy-decodes, and a resumed run batches items differently, so the sampling
stream differs between runs. Four items of run-to-run noise on 150 is the resolution of these
thinking-mode numbers, which is another reason to trust the paired sign tests over raw
percentage gaps.

### The three statements this licenses

1. **Their published adapter does not beat stock** on MATH-500: 92.0% vs 93.3%, p = 0.7266. On
   the article's own model, at a budget where stock is not truncated, the accuracy benefit is
   absent.
2. **Our no-loop control exactly matches their adapter**: 92.0% vs 92.0%, p = 1.0000, 4 wins
   each, while using 8% fewer thinking tokens (1,091 vs 1,192). A model with no recurrent state
   reproduces their checkpoint's accuracy *and* its compression.
3. **The compression is real; the accuracy claim is not.** Every retrofit arm cuts tokens 25-31%
   against stock, and none moves accuracy measurably.

This also settles the fairness worry below: their post-RLVR checkpoint trained on a private
corpus lands exactly on our stage-1B control, so neither the stage gap nor the corpus
difference rescues the looping claim.

## What this says

**Nothing in the recipe reaches significance at 27B.** Not loop vs control, not either retrofit
against stock. The loop arm leads numerically on both benchmarks but well inside noise.

**The reason is visible in the stock baseline.** This model already reasons in 1,588 tokens and
truncates on 2 of 150 MATH-500 problems. The 9B and A3B rambled for ~7,000 tokens and truncated
on ~20%. There was no verbosity to compress and no timeout failures to recover -- and recovering
those failures is where the large gains on the smaller models came from (see the budget
correction in `RESULTS_9B.md`). The recipe's headline effect shrinks as the base model gets
stronger, and at 27B it is gone.

**Looping costs compute here, consistently.** T=2 re-runs 16 of 64 layers, so +25% per token,
while the control is deployable as a single pass:

| | tokens loop vs ctrl | net compute |
|---|---|---|
| MATH-500 | +17.7% (loop *longer*) | **+47.1%** |
| MMLU-Pro | -13.8% | **+7.8%** |

Worse than the control in both cases at identical accuracy. Note MATH-500 reverses the 9B and
A3B pattern: there the loop arm was shorter than the control, here it is longer.

## Caveat on comparing to their adapter

Their checkpoint is post-RLVR and trained on their private corpus
(`sliderforthewin/loopedqwen-v3-staging`, 401); ours stop at stage 1B on a public
reconstruction. On the 9B, RLVR was worth ~1 point and ~17% tokens on the easier benchmark
only, so the stage gap is small but real and favours theirs. If their adapter beats our
reproduction, the honest reading is that their *corpus* is better than our reconstruction --
not that looping works and our control refutes it, since our own loop-vs-control contrast is
internally valid either way.
