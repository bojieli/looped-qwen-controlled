# Looped Qwen, with a control

Can a small looped adapter make a model think less? **Yes for Qwen 3.5/3.6, no for Qwen4 and others.**

This repository holds the code, training data, per-problem model outputs and figures behind the
article in [`article/x_article.md`](article/x_article.md). Adapter checkpoints are on Hugging Face:
<https://huggingface.co/boj-pine/looped-qwen-controlled-adapters>.

Read the article: [English](https://01.me/en/2026/12/looped-adapter-qwen-think-less/) ·
[中文](https://01.me/2026/12/looped-adapter-qwen-think-less/). The looped adapter design, code and
published adapters tested here are by Jason Titus ([@jasontitus](https://x.com/jasontitus)).

![Across eight models, a looped adapter cuts thinking reliably on only two](article/fig8_eight_models.png)

## What a looped adapter is

A looped model runs a block of its middle layers twice per token. A looped adapter retrofits this
onto an existing model: the base weights stay frozen, and a small set of low-rank weight updates plus
a gate (which controls how much of the first pass the second pass sees) is trained for a few hundred
to a couple of thousand steps on concise reasoning examples. The claim under test is that this makes a model reason in fewer
"thinking" tokens, and more accurately.

## What we did

Every looped run has a twin: same base model, same data, same steps, same seed, no loop
("fine-tune only"). We compare stock model, fine-tune only and looped adapter on the same problems,
with the same thinking budget, across several training seeds.

## Findings

| Model | Seeds | Looped adapter vs fine-tune only (mean thinking tokens) | Accuracy vs fine-tune only |
|---|---|---|---|
| Qwen3.6-35B-A3B | 5 | GSM8K -50 to -72%, MATH-500 -10 to -47%, MMLU-Pro -13 to -45%; shorter in all 15 comparisons | about 1.5-2 points lower on the two maths sets, tied on MMLU-Pro |
| Qwen3.5-35B-A3B | 2 | GSM8K -40%, -60%; MATH-500 -56%, -60%; MMLU-Pro -71%, -78% | no difference |
| Qwen4-35B-A3B | 2, three looped designs | nothing consistent across seeds | no difference |
| Qwen3-30B-A3B | 3 | -12% to +9% | no difference |
| Qwen3.8-27B (dense) | 3 | sign flips between seeds | no difference |
| Qwen3.5-9B (dense) | 3 | MATH-500 -20 to -50%; GSM8K -22 to +9% | no difference |
| Qwen3-Next-80B-A3B, gpt-oss-20b | 1 each | 0% to +27% | no gain |

- **Fine-tuning alone does most of the shortening.** On Qwen3.6-35B it cuts thinking tokens by
  65-76% with no loop.
- **On Qwen3.5/3.6 the loop adds a real, causal cut.** Zeroing the gate at test time, so the second
  pass cannot see the first, takes GSM8K reasoning from 253 tokens back to 2,145 (longer on 150 of
  150 problems, three seeds). Replacing the first pass's output with a constant does the same.
- **On Qwen4 nothing separates from fine-tune only**, and fine-tuning on concise traces only
  reproduces Qwen4's built-in low-effort setting. Stock Qwen4 already thinks 6-18x less than stock
  Qwen3.6 on the same problems.
- **No looped adapter improved accuracy over its twin on any model.**
- **The published Looped Qwen4 gains did not reproduce** in three reruns with the author's own code
  and settings (LiveCodeBench v6: stock 61.1%, looped 60.0%; published 48.3% -> 66.7%). Two runs of
  the same stock model disagree on 6-12 of the 60 problems.
- **A widely shared AIME 2024 result (40% -> 60% at a 4,096-token limit) is the limit, not the loop.**
  12-13 of the 30 problems need more than 4,096 tokens for both models. Recounting our three
  full-length runs under that limit gives 53% stock and 57% looped; with room to finish, 91% and 90%.

Caveats: the Qwen3.x thinking-token results use the final training checkpoint for every arm; the
Qwen4 results use the checkpoint with the lowest held-out loss for every arm. The 9B, 27B and 80B
rows were scored without the thinking budget. The 80B and gpt-oss rows are one seed each.

[`RESULTS.md`](RESULTS.md) has the current tables. `notes/` holds the working notes written during
the project; they are kept for the record and are partly superseded.

## Layout

| Path | Contents |
|---|---|
| `article/` | The article and its figures |
| `RESULTS.md`, `notes/` | Current result tables; historical working notes |
| `figs/` | Other figures, including stock Qwen3.6 vs Qwen4 comparisons |
| `loopedqwen/` | Model and training code (see Attribution) |
| `tools/` | Our evaluation, staging, analysis and figure scripts for the Qwen3.x runs (MLX) |
| `tools/q4/`, `q4/`, `q4c/` | Qwen4 runs (PyTorch + vLLM): evaluation, the recheck of published numbers, training, concise-trace generation |
| `data_gen/` | Training data: model-written reasoning traces per base model; `data_gen/q4c/` is the Qwen4 concise-trace set |
| `data_ext/` | Copies of public benchmark and source files used to build prompts |
| `runs/<run>/eval*/` | Per-problem outputs (`*.jsonl`: id, correct, tokens, thinking tokens, full text) and summaries for every arm |
| `runs/q4_recheck*/` | The three-repeat rerun of the published Qwen4 adapter |
| `runs/q4c_eval/`, `runs/q4c_logs/analysis.txt` | Qwen4 concise-trace evaluation rows and paired comparisons |

Run names: `v3_<model>_loop[_sK]` and `v3_<model>_ctrl[_sK]` are the looped adapter and its twin
for seed K (`a3b` = Qwen3.6-35B, `a35` = Qwen3.5-35B, `30b`, `27b`, `9b`, `80b`, `gptoss`);
`loopnolink` is the looped adapter with its gate zeroed at test time; `glm` is the per-token-gate
design; `v4_*_oc` is the "open channel" recipe; `ocl` is the original recipe with open-channel
connectors. `q4_*` and `q4c_*` are Qwen4.

`tools/budget_table.py` prints the looped-vs-twin tables for the Qwen3.x runs;
`tools/fig_article*.py` and `tools/fig_xpost*.py` regenerate the figures.

## Attribution and licences

- `loopedqwen/` is derived from [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)
  at commit `556e3e6c446a0323f672390d5ca05ad9ab2e3e84` (MIT, copyright Jason Titus; licence kept in
  `loopedqwen/LICENSE`). We added the matched no-loop control, the per-token gate, the test-time
  link ablations and thinking-budget support. Its archive and old runs are not
  included. `loopedqwen/data/` holds the two task modules the trainer imports, the first-stage
  training file (`distilled_coding.jsonl`) and the rebuilt public training set (`v3_bugopt/`) that
  `tools/prep_v3.py` turns into the per-model files in `data_gen/`. The Qwen4 scripts build on
  [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next).
- Everything else in this repository is ours and is released under the MIT licence (`LICENSE`).
- Training and test problems come from public datasets and remain under their own terms: GSM8K,
  MATH, MMLU-Pro, NuminaMath-CoT, APPS, CodeContests (Codeforces, AtCoder), LeetCode problem sets,
  AIME 1983-2025, LiveCodeBench and HumanEval+. Problem statements belong to their original
  authors; if you hold rights to any of this text and want it removed, open an issue.
- Reasoning traces in `data_gen/` and model outputs in `runs/` were generated by the Qwen models
  named in each directory.
