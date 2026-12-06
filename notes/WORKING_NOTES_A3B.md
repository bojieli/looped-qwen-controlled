# Looped Qwen3.6-35B-A3B (MoE) — authors' recipe with a matched no-loop control

> **Historical working notes.** Written while the project was running and kept for the record. Parts are superseded: early results here predate the shared thinking budget, the link ablations, the per-token-gate and revised designs, and all Qwen4 work. The current numbers are in [`RESULTS.md`](../RESULTS.md) and the article in [`article/x_article.md`](../article/x_article.md). File names such as `RESULTS_9B.md` in the text refer to the `WORKING_NOTES_*.md` files in this folder.

Same protocol as `RESULTS_9B.md`: the article's multi-stage recipe (v2 concise warm start ->
stage 1A -> stage 1B), run twice — once with recurrent depth, once with a matched control that
has no loop state (`--mode anchor_reset --no-mixer --force-passes 2 --lora-rank 24`). Core
layers 16-28 of 40. Because `anchor_reset` + `--no-mixer` makes pass 1 independent of pass 0,
and pass 0 is never supervised, the control is effectively a **single-pass LoRA model**: it
controls for recurrence *and* extra depth at once.

Thinking mode uses a **16384**-token cap. At 8192 the stock models truncate heavily, and a
truncated generation is scored wrong, which flatters any arm trained to be brief. The
answer-only probe is graded leniently for every arm (`tools/regrade_bare.py`), because the
brevity-trained adapters answer with a naked number or letter instead of `\boxed{}`.

## Headline: on MoE, recurrence helps — the opposite of the dense result

| Benchmark | Mode | Stock | Loop T=2 | Control | loop vs ctrl (sign test) |
|---|---|---|---|---|---|
| GSM8K | thinking | 95.3% | 92.0% | 92.7% | 9/10, p = 1.0000 |
| MATH-500 | thinking | 80.0% | 89.3% | 88.7% | 10/9, p = 1.0000 |
| MATH-500 | non-thinking | 82.5% | 84.5% | 87.0% | 1/6, p = 0.125 |
| **HumanEval+** | non-thinking | 92.1% | **92.1%** | 87.8% | **7/0, p = 0.0156** |
| LeetCode | non-thinking | 40.0% | 42.0% | 40.0% | 12/9, p = 0.664 |
| MMLU-Pro | non-thinking | 82.5% | 80.5% | 81.5% | 7/9, p = 0.804 |
| GSM8K | answer-only | 45.2% | 44.0% | 41.2% | 43/29, p = 0.125 |
| **MATH-500** | answer-only | 46.8% | **41.0%** | 35.6% | **57/30, p = 0.0050** |
| **MMLU-Pro** | answer-only | 50.4% | **58.2%** | 50.8% | **49/12, p = 0.00004** |

Three significant wins for recurrence, zero significant losses.

## The architecture flip

Same adapter design, same recipe, same control methodology, opposite outcomes:

| | Dense 9B | Sparse A3B |
|---|---|---|
| MMLU-Pro answer-only | **-6.6** (p < 0.0001) | **+7.4** (p < 0.0001) |
| MATH-500 answer-only | -0.6 (n.s.) | **+5.4** (p = 0.005) |
| HumanEval+ non-thinking | -2.4 | **+4.3** (p = 0.016) |
| Thinking accuracy | tie (p = 1.0 x2) | tie (p = 1.0 x2) |

Recurrent depth degrades latent computation in the dense model and significantly improves it in
the sparse one.

**Mechanism (hypothesis, consistent with the data but not established by it):** in an MoE each
pass re-runs the router, so T=2 can select *different experts* on the second pass over an
updated hidden state — extra capacity per token without widening the model. A dense model
re-running identical weights over the same representation has no new capacity to add and
apparently just perturbs it. The answer-only probe is where this should show up, since it
measures what the forward pass computes with no chain-of-thought to lean on.

## Efficiency: also favourable, and benchmark-dependent

T=2 re-runs 12 of 40 layers, so +30% compute per token, while the control is deployable as a
single pass at 1.0x:

| | thinking tokens: stock / loop / ctrl | loop vs ctrl | net compute |
|---|---|---|---|
| GSM8K | 2,767 / **295** / 714 | -58.7% | **-46.3%** |
| MATH-500 | 6,931 / **1,241** / 1,787 | -30.5% | **-9.7%** |
| (dense 9B MATH-500) | 7,292 / 2,008 / 2,664 | -24.6% | -5.8% |

Positive on both MoE benchmarks, versus a wash on dense. The spread (46% vs 10%) is large, so
the defensible claim is "a modest-to-moderate net inference saving on MoE, none on dense", not
one number. Looping also needs a separate KV cache per pass for the core layers, so its memory
cost is higher than the FLOP accounting shows.

## What the recipe itself does (both arms, vs stock)

+9 points on MATH-500 thinking with 4.5-5.6x fewer tokens; flat on GSM8K thinking; roughly
neutral non-thinking; and it *costs* 5-11 points of answer-only math accuracy. As on the dense
9B, the accuracy gains in thinking mode are reproduced by the control, so they come from the
SFT data rather than from recurrence.

## Caveats

- One seed, one checkpoint per arm; 150 items (thinking), 164-500 (other modes).
- Stock truncated on 26/150 MATH-500 thinking items even at 16k, so its 80.0% is a floor.
- Stage 2 (RLVR) not run for the MoE. On the 9B it was worth ~1 point and ~17% tokens on the
  easier benchmark only.
- The three significant wins are all in modes that suppress or forbid chain-of-thought. In
  thinking mode — the mode the article is about — recurrence ties the control exactly.
