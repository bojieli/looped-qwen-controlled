# Results

Current numbers behind the article ([`article/x_article.md`](article/x_article.md)). Every looped
adapter is compared with a no-loop control trained on the same data, steps and seed. Unless noted,
all arms are evaluated with the same thinking budget. Earlier working notes are in [`notes/`](notes/).

## Qwen3.6-35B-A3B (5 seeds) and Qwen3.5-35B-A3B (2 seeds)

Mean thinking tokens per problem (accuracy), 150 problems per benchmark, averaged over seeds.

| Model | Benchmark | Stock | No-loop control | Looped adapter | Looped vs control, by seed |
|---|---|---|---|---|---|
| Qwen3.6 | GSM8K | 2,822 (96.7%) | 747 (96.5%) | 268 (95.3%) | -63, -72, -50, -66, -64% |
| Qwen3.6 | MATH-500 | 6,243 (94.0%) | 1,918 (92.9%) | 1,286 (91.2%) | -43, -20, -10, -47, -36% |
| Qwen3.6 | MMLU-Pro | 6,051 (85.3%) | 1,697 (84.0%) | 1,134 (83.1%) | -29, -45, -28, -43, -13% |
| Qwen3.5 | GSM8K | 3,118 (96.7%) | 597 (96.7%) | 285 (97.3%) | -60, -40% |
| Qwen3.5 | MATH-500 | 6,177 (93.3%) | 2,555 (90.7%) | 1,072 (92.3%) | -56, -60% |
| Qwen3.5 | MMLU-Pro | not run | 4,346 (84.7%) | 1,099 (85.3%) | -71, -78% |

The looped adapter is shorter than its control in all 21 seed-by-benchmark comparisons. Medians on
Qwen3.6 seed 0 (stock / control / looped): GSM8K 1,633 / 308 / 178, MATH-500 3,982 / 804 / 484,
MMLU-Pro 3,932 / 752 / 576. Per problem on that seed the looped adapter is shorter on 118, 115 and
93 of 150.

Qwen3.6, pooled over GSM8K and MATH-500 and all seeds, paired accuracy: the looped adapter wins 34
problems and loses 56 against its control. In batched serving the second pass costs about a third
more time per token.

### Gate ablations (Qwen3.6, GSM8K, mean thinking tokens)

| Seed | Looped adapter | Gate zeroed | First pass replaced by a constant |
|---|---|---|---|
| 0 | 253 | 2,145 | 2,347 |
| 1 | 276 | 2,343 | not run |
| 3 | 269 | 2,334 | 2,342 |

Stock is 2,822. Zeroing the gate makes reasoning longer on 150 of 150 problems on every seed, with
no significant change in accuracy. The trained gate is about 1% open. The ablation was not completed
on MATH-500.

## Eight models

Change in mean thinking tokens, looped adapter relative to its control, over all seeds and benchmarks.

| Model | Seeds | Range | Reading |
|---|---|---|---|
| Qwen3.6-35B-A3B | 5 | -72% to -10% | shorter every time |
| Qwen3.5-35B-A3B | 2 | -78% to -40% | shorter every time |
| Qwen3.5-9B * | 3 | -50% to +9% | shorter on MATH-500 only |
| Qwen3.8-27B * | 3 | -32% to +18% | sign changes between seeds |
| Qwen3-30B-A3B | 3 | -12% to +9% | no difference |
| Qwen3-Next-80B-A3B * | 1 | 0% to +7% | no difference |
| gpt-oss-20b | 1 | +13% to +27% | longer |
| Qwen4-35B-A3B | 2, three designs | -25% to +41% | no difference |

\* Evaluated without the thinking budget, so weaker evidence.

## Qwen4-35B-A3B

Stock Qwen4 uses 25-37x fewer thinking tokens than stock Qwen3.6 at the median on GSM8K, MATH-500
and MMLU-Pro, at 2-3 points lower accuracy. Training data: 2,185 verified traces sampled from Qwen4
itself, a median 65% shorter than its usual reasoning, with no test overlap. Every arm uses the
checkpoint with the lowest held-out loss. Mean thinking tokens (accuracy), averaged over two seeds:

| Arm | MATH-500 | AIME 2025 | LiveCodeBench v6 |
|---|---|---|---|
| Stock, highest effort | 509 (93.3%) | 7,441 (90.0%) | 9,888 (67.8%) |
| Stock, low effort | 309 (93.3%) | 6,527 (81.1%) | 8,538 (58.3%) |
| No-loop control | 382 (94.3%) | 7,124 (90.0%) | 8,567 (58.9%) |
| Looped, original design | 412 (93.3%) | 7,305 (88.4%) | 8,945 (61.4%) |
| Looped, revised design | 393 (94.3%) | 8,202 (87.3%) | 8,819 (60.3%) |
| Looped, per-token gate | 347 (93.7%) | 6,983 (90.0%) | 8,608 (58.4%) |

No looped design is consistently shorter or more accurate than the control across both seeds. Gates
after training: 0.2% open (original), 1.9% (revised), 0.01-0.05% (per-token, first pass). Per-seed
rows and paired tests are in `runs/q4c_logs/analysis.txt`.

## Rerun of the published Qwen4 adapter

Three runs each with the author's serving code, harness and settings.

| Benchmark | Published stock -> looped | Our stock | Our looped | Paired wins / losses |
|---|---|---|---|---|
| LiveCodeBench v6 (60) | 48.3% -> 66.7% | 61.1% | 60.0% | 14 / 16 |
| AIME 2024 (30) | 86.7% -> 93.3% | 91.1% | 90.0% | 2 / 3 |
| AIME 2025 (30) | 86.7% -> 90.0% | 88.9% | 91.1% | 3 / 1 |

Two runs of the same stock model disagree on 6-12 of the 60 LiveCodeBench problems.

### AIME 2024 under a 4,096-token limit

Rescoring the same three full-length runs to count only answers that are correct and finished
within 4,096 tokens (not a rerun with the limit enforced):

| | Stock | Looped, 3 passes |
|---|---|---|
| Solved, no tight limit | 27, 27, 28 (91%) | 26, 27, 28 (90%) |
| Solved within 4,096 tokens | 14, 17, 17 (53%) | 15, 18, 18 (57%) |
| Mean tokens per problem | 6,700-8,500 | 6,100-8,900 |

12-13 of the 30 problems need more than 4,096 tokens for both. On AIME 2025 the same rescoring
gives 46% and 47%.
