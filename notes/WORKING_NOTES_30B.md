# Qwen3-30B-A3B — the second MoE, replicating the Qwen3.6-35B-A3B result

> **Historical working notes.** Written while the project was running and kept for the record. Parts are superseded: early results here predate the shared thinking budget, the link ablations, the per-token-gate and revised designs, and all Qwen4 work. The current numbers are in [`RESULTS.md`](../RESULTS.md) and the article in [`article/x_article.md`](../article/x_article.md). File names such as `RESULTS_9B.md` in the text refer to the `WORKING_NOTES_*.md` files in this folder.

Independent replication of the MoE finding on a different MoE: 48 layers and 128 experts x 768
wide, versus Qwen3.6-35B-A3B's 40 layers and 256 x 512, from a different pretraining run and
model generation, with active parameters held at ~3B. Same recipe (v2 -> 1A -> 1B), same matched
control (`--mode anchor_reset --no-mixer --force-passes 2`, provably single-pass-equivalent),
core 16-32, both arms on byte-identical data (md5-verified across machines).

Architecture shims were needed: `qwen3_moe` has no `shared_expert` and no `is_linear`, so the
MoE training patch gained a variant for `Qwen3MoeSparseMoeBlock` and all six `is_linear` uses
became `getattr(..., False)`. Regression-tested on the A3B before use.

## Results

Answer-only is graded leniently for every arm (`tools/regrade_bare.py`); strict `\boxed{}`
grading is not comparable across arms that differ in output format.

| Benchmark | Mode | Stock | Loop T=2 | Control | loop vs control |
|---|---|---|---|---|---|
| **MMLU-Pro** | answer-only | 52.0% | 51.4% | **42.6%** | 61/17, **p < 0.0001** |
| **GSM8K** | answer-only | 29.0% | 30.0% | **21.4%** | 70/27, **p < 0.0001** |
| MATH-500 | answer-only | 29.6% | 28.0% | 25.4% | 44/31, p = 0.165 |
| HumanEval+ | non-thinking | 88.4% | 87.2% | 87.8% | 2/3, p = 1.0000 |
| MATH-500 | non-thinking | 82.0% | 84.0% | 83.0% | 9/7, p = 0.804 |
| MMLU-Pro | non-thinking | 69.0% | 68.0% | 68.0% | 18/18, p = 1.0000 |
| LeetCode | non-thinking | 30.7% | 29.3% | 32.7% | 3/8, p = 0.227 |

Thinking mode, 16k cap, 150 paired items:

| Benchmark | Stock | Loop T=2 | Control | loop vs control |
|---|---|---|---|---|
| **GSM8K** | 96.7% @ 1,751 tok | **97.3% @ 1,200** | 92.7% @ 1,240 | 7/0, **p = 0.0156** |
| MATH-500 | 89.3% @ 3,892 | 89.3% @ 3,236 | 83.3% @ 3,243 | 14/5, p = 0.0636 |

This is the only thinking-mode loop win in the study (the 9B's apparent +8.0 was the token-budget
artifact retracted in `RESULTS_9B.md`; the A3B and 27B were null). The structure matches the
answer-only probes on this model: the **control loses** against stock (-4.0 on GSM8K, -6.0 on
MATH-500) while the loop arm holds at stock. Protective, not additive.

The token accounting still does not favour recurrence: 1,200 vs 1,240 tokens is only -3%, so
after the +33%-per-token cost of T=2 on this architecture (12 of 40 layers re-run), looping is
**29% more expensive** than the single-pass control for that recovered accuracy. And the cheapest
option is neither arm: stock matches the loop arm at 96.7% without any retrofit.

## What it shows

**Two significant wins for recurrence, zero losses**, and the structure is cleaner than on the
first MoE: every effect sits in the answer-only probe, and non-thinking mode is flat on all four
benchmarks.

**The mechanism is protective, not additive.** On both significant wins the loop arm sits at
stock while the *control collapses*: MMLU-Pro 52.0 -> 42.6 (-9.4) and GSM8K 29.0 -> 21.4 (-7.6).
Brevity training damages a single-pass MoE's latent computation, and recurrence prevents that
damage. On the first MoE the same +7.4 gap arose the other way round -- the loop arm gained above
stock while its control held -- so the gap replicates even though its decomposition differs.

This also fits the router probe (`RESULTS.md`): cross-pass state buys only ~12% more effective
expert capacity, far too little to manufacture 8 points of new capability, but entirely
consistent with preserving capability that would otherwise be lost.

## A correction worth recording

I first wrote this up as a **failed** replication, because the 30B loop arm lands on stock
(51.4 vs 52.0, p = 0.766). That was the wrong comparison: the claim concerns recurrence, which
requires the matched control, not stock. Against the control the effect is +8.8 points at
p < 0.0001, slightly larger than the first MoE's +7.4.

## Caveats

- One seed per arm here; a second training seed on the first MoE is running as a further check.
- MATH-500 answer-only trends the same way (+2.6) but does not reach significance.
- The 30B is a weaker base model than the A3B (MMLU-Pro non-thinking 69.0% vs 82.5%), being an
  earlier generation, so absolute numbers are not comparable across the two MoEs -- only the
  within-model loop-vs-control contrasts are.
